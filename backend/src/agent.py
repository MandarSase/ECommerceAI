#!/usr/bin/env python3
import json
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, List, Dict
from datetime import datetime
from dotenv import load_dotenv
import uuid

from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    RoomInputOptions,
    WorkerOptions,
    cli,
    function_tool,
    RunContext,
)
from livekit.plugins import silero, deepgram, google, murf, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

# -------------------------
# Logging
# -------------------------
logger = logging.getLogger("shop_agent")
logger.setLevel(logging.INFO)
h = logging.StreamHandler()
h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
logger.addHandler(h)

load_dotenv(".env.local")

# -------------------------
# Paths & Data
# -------------------------
BASE = Path(__file__).resolve().parent
CATALOG_FILE = BASE / "shared-data" / "catalog.json"
ORDERS_DIR = BASE / "shared-data" / "orders"
ORDERS_DIR.mkdir(parents=True, exist_ok=True)

def load_catalog():
    with open(CATALOG_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def load_customer_orders(customer_name: str):
    file_path = ORDERS_DIR / f"{customer_name.lower()}.json"
    if file_path.exists():
        try:
            data = file_path.read_text().strip()
            if not data:
                return []
            return json.loads(data)
        except json.JSONDecodeError:
            return []
    return []

def save_customer_orders(customer_name: str, orders: List[Dict]):
    file_path = ORDERS_DIR / f"{customer_name.lower()}.json"
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(orders, f, indent=2)

# -------------------------
# Shop State
# -------------------------
@dataclass
class ShopState:
    customer_name: str = None
    category: str = None
    gender: str = None
    style: str = None
    size: str = None
    price_limit: Optional[int] = None
    filtered_items: List[Dict] = None
    cart: List[Dict] = None
    orders: List[Dict] = None

    def __post_init__(self):
        if self.filtered_items is None:
            self.filtered_items = []
        if self.cart is None:
            self.cart = []
        if self.orders is None:
            self.orders = []

# -------------------------
# Userdata wrapper
# -------------------------
class UD:
    pass

# -------------------------
# Helper functions
# -------------------------
def filter_items(catalog, category=None, gender=None, style=None, size=None, max_price=None):
    items = catalog.get(category, [])
    if gender:
        items = [i for i in items if i.get("gender") == gender]
    if style:
        items = [i for i in items if i.get("style") == style]
    if size:
        items = [i for i in items if "size" in i and size in i["size"]]
    if max_price:
        items = [i for i in items if i["price"] <= max_price]
    return items

def summarize_items(items):
    return "\n".join([f"{idx+1}. {i['name']} - {i['price']} {i['currency']}" for idx, i in enumerate(items)])

def calculate_total(cart):
    return sum(item["price"] * item["quantity"] for item in cart)

# -------------------------
# Tools
# -------------------------
@function_tool
async def record_customer_name(ctx: RunContext, name: str) -> str:
    userdata: UD = ctx.userdata
    name_clean = name.strip()
    userdata.shop.customer_name = name_clean
    userdata.shop.orders = load_customer_orders(name_clean)
    return f"Hello {name_clean}! Let's start shopping. What category are you interested in? (groceries, clothes, tech)"

@function_tool
async def select_category(ctx: RunContext, category: str) -> str:
    userdata: UD = ctx.userdata
    category = category.lower()
    catalog = load_catalog()
    if category not in catalog:
        return f"Sorry, {category} is not available. Choose from groceries, clothes, tech."
    userdata.shop.category = category
    if category == "clothes":
        return "Do you want male or female clothes?"
    else:
        return "Any price limit? (type 'no' if none)"

@function_tool
async def select_gender(ctx: RunContext, gender: str) -> str:
    userdata: UD = ctx.userdata
    userdata.shop.gender = gender.lower()
    return "Which style do you prefer? (traditional, western)"

@function_tool
async def select_style(ctx: RunContext, style: str) -> str:
    userdata: UD = ctx.userdata
    userdata.shop.style = style.lower()
    return "Which size do you want? (S, M, L, XL)"

@function_tool
async def select_size(ctx: RunContext, size: str) -> str:
    userdata: UD = ctx.userdata
    userdata.shop.size = size.upper()
    return "Any price limit? (or type 'no')"

@function_tool
async def select_price(ctx: RunContext, price: str) -> str:
    userdata: UD = ctx.userdata
    if price.lower() != "no":
        try:
            userdata.shop.price_limit = int(price)
        except ValueError:
            return "Invalid price input. Please enter a number or 'no'."
    catalog = load_catalog()
    shop = userdata.shop
    items = filter_items(
        catalog,
        category=shop.category,
        gender=shop.gender,
        style=shop.style,
        size=shop.size,
        max_price=shop.price_limit
    )
    shop.filtered_items = items
    if not items:
        return "No items found with these filters. Please try a different category or price."
    return "Here are the items I found:\n" + summarize_items(items) + "\nSelect item numbers separated by comma (e.g., 1,2)"

@function_tool
async def add_to_cart(ctx: RunContext, selection: str) -> str:
    userdata: UD = ctx.userdata
    shop = userdata.shop

    if not shop.filtered_items:
        return "No items available to add. Please filter items first."

    try:
        selected_indices = [int(x.strip()) - 1 for x in selection.split(",")]
    except ValueError:
        return "Invalid selection. Please enter numbers separated by commas (e.g., 1,2)."

    added_items = []
    for idx in selected_indices:
        if 0 <= idx < len(shop.filtered_items):
            item = shop.filtered_items[idx]
            item_copy = item.copy()
            item_copy["quantity"] = 1
            shop.cart.append(item_copy)
            added_items.append(item_copy["name"])

    if not added_items:
        return "No valid items were added. Please check your selection."

    total = calculate_total(shop.cart)
    return (
        f"Added to cart: {', '.join(added_items)}. "
        f"Current total: {total} INR.\n"
        "Do you want to add more items? (yes to continue shopping / no to confirm order)"
    )

@function_tool
async def confirm_order(ctx: RunContext, confirm: str) -> str:
    userdata: UD = ctx.userdata
    shop = userdata.shop

    if confirm.lower() == "yes":
        # Reset filters to allow adding more items
        shop.category = None
        shop.gender = None
        shop.style = None
        shop.size = None
        shop.price_limit = None
        shop.filtered_items = []
        return "Okay, let's add more items. Please choose the category."

    else:
        if not shop.cart:
            return "No items in the cart to confirm."

        if not shop.customer_name:
            return "Cannot confirm order: customer name is unknown."

        # Create order
        order = {
            "id": str(uuid.uuid4()),
            "items": shop.cart.copy(),
            "total": calculate_total(shop.cart),
            "currency": "INR",
            "created_at": datetime.now().isoformat()
        }

        # Append to existing orders and save
        shop.orders.append(order)
        save_customer_orders(shop.customer_name, shop.orders)

        # Clear cart for next order
        shop.cart = []

        return f"Order confirmed! Order ID: {order['id']}, Total: {order['total']} INR"

@function_tool
async def last_order(ctx: RunContext) -> str:
    userdata: UD = ctx.userdata
    shop = userdata.shop
    if not shop.orders:
        return "No previous orders."
    order = shop.orders[-1]
    items = ", ".join([f"{i['name']} x{i['quantity']}" for i in order["items"]])
    return f"Your last order ({order['id']}): {items} - Total {order['total']} INR"

# -------------------------
# Agent
# -------------------------
class ShopAgent(Agent):
    def __init__(self):
        instructions = """
You are a shopping assistant.
Guide the user dynamically to add items, confirm orders, and save orders per customer.
"""
        tools = [
            record_customer_name,
            select_category,
            select_gender,
            select_style,
            select_size,
            select_price,
            add_to_cart,
            confirm_order,
            last_order
        ]
        super().__init__(instructions=instructions, tools=tools)

# -------------------------
# Entrypoint
# -------------------------
def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()

async def entrypoint(ctx: JobContext):
    userdata = UD()
    userdata.shop = ShopState()

    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(model="gemini-2.5-flash"),
        tts=murf.TTS(voice="en-US-matthew", style="Promo", text_pacing=True),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata.get("vad"),
        userdata=userdata,
        preemptive_generation=True
    )

    userdata.agent_session = session
    await ctx.connect()

    await session.start(
        agent=ShopAgent(),
        room=ctx.room,
        room_input_options=RoomInputOptions(noise_cancellation=noise_cancellation.BVC())
    )

    await session.say("Welcome! Please tell me your name to start shopping.")
    await session.run()

# -------------------------
# Run Worker
# -------------------------
if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
