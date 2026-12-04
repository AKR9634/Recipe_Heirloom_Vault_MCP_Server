from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastmcp import FastMCP

from app.config.settings import get_settings
from app.database.connection import close_pool, init_pool
from app.database.schema import apply_schema
from app.mcp.tools import food_image as food_image_tools
from app.mcp.tools import recipe_story as recipe_story_tools
from app.mcp.tools import recipes as recipe_tools


settings = get_settings()


@asynccontextmanager
async def lifespan(server: FastMCP) -> AsyncIterator[None]:
    print("lifespan: applying schema", flush=True)
    await apply_schema(settings.database_url)
    print("lifespan: creating pool", flush=True)
    await init_pool(settings.database_url)
    print("lifespan: ready", flush=True)
    try:
        yield
    finally:
        await close_pool()


mcp = FastMCP(settings.mcp_server_name, lifespan=lifespan)

recipe_tools.register_tools(mcp)
food_image_tools.register_tools(mcp)
recipe_story_tools.register_tools(mcp)
