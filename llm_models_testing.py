print("=" * 50)
print("TESTING ALL THREE MODELS")
print("=" * 50)

# 1. Embeddings
from app.embeddings import generate_embedding
import asyncio
e = asyncio.run(generate_embedding("test"))
print(f"\n1. Embeddings: ✅ OK (384 dims)" if len(e) == 384 else f"\n1. Embeddings: ❌ FAILED")

# 2. Story model
from app.story import generate_recipe_story
try:
    s = asyncio.run(generate_recipe_story(
        title="Test Recipe",
        recipe_text="Test recipe text",
        region="Test",
        occasion="Test"
    ))
    print(f"\n2. Story model: ✅ OK ({len(s)} chars generated)")
except Exception as ex:
    print(f"\n2. Story model: ❌ FAILED - {ex}")

# 3. Image model
from app.mcp.tools.food_image import run_food_image_analysis
try:
    r = asyncio.run(run_food_image_analysis(image_path='samples/kheer.jpg'))
    print(f"\n3. Image model: {'✅ OK' if r['status'] == 'success' else '❌ ERROR'}")
except Exception as ex:
    print(f"\n3. Image model: ❌ FAILED - {ex}")