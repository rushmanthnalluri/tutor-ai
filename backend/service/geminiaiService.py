import asyncio
from functools import lru_cache
from datetime import datetime, timezone
from google import genai
from google.genai import types
from transformers import AutoTokenizer

from core.config import settings

client = genai.Client(api_key=settings.gemini_api_key)




async def generateResponse(data, db, payload):
    try:
        prompt = f"""
        Answer the following question in {data.language}

        Question:
        {data.query}
        """
        response = await client.aio.models.generate_content(
            model=settings.gemini_model, contents=prompt
        )

        usage = response.usage_metadata

        inputTokens = usage.prompt_token_count
        outputTokens = usage.candidates_token_count
        totalTokens = usage.total_token_count

        tokenEconomics = await calculateTokenEconomics(inputTokens, outputTokens, totalTokens)
        analyzeToken = await analyzeTokenization(data)

        economicsData={
            "userid": payload["userid"],
            "model": settings.gemini_model,
            "query": data.query,
            "language": data.language,
            "tokeneconomics": tokenEconomics,
            "analyzeToken": analyzeToken,
            "createdat": datetime.now(timezone.utc)
        }

        tokeneconomics_collection = db["tokeneconomics"]

        #Delete existing history from DB
        await tokeneconomics_collection.delete_one(
            {"userid": payload["userid"]})

        #Insert into DB
        await tokeneconomics_collection.insert_one(economicsData)

        return {
            "status": True,
            "response": response.text,
        }
    except Exception as e:
        return {
            "status": False,
            "message": str(e),
        }


async def generateStreamResponse(data):
    try:
        prompt = f"""
        Your answer will be in the mentioned language: {data.language}
        Question: {data.query}
        """
        async for chunk in await client.aio.models.generate_content_stream(
            model=settings.gemini_model, contents=prompt
        ):
            if chunk.text:
                yield chunk.text
    except Exception as e:
        yield f"\n[ERROR]: {str(e)}"


async def generateResponseImage(data, image=None):
    try:
        prompt = f"""
        Your answer will be in the mentioned language: {data.language}
        Question: {data.query}
        """
        contents = [prompt]

        if image:
            image_bytes = await image.read()
            contents.append(
                types.Part.from_bytes(
                    data=image_bytes, mime_type=image.content_type
                )
            )

        response = await client.aio.models.generate_content(
            model=settings.gemini_model, contents=contents
        )
        return {
            "status": True,
            "response": response.text,
        }
    except Exception as e:
        return {
            "status": False,
            "message": str(e),
        }


async def generateVideoResponse(data):
    try:
        prompt = f"""
        Your answer must be in the following language:
        {data.language}

        Question: {data.query}

        Analyze the YouTube video provided.
        Explain the concepts clearly.
        Provide an accurate and detailed answer.
        """
        contents = [
            prompt,
            types.Part(
                file_data=types.FileData(
                    file_uri=str(data.youtube_url),
                    mime_type="video/mp4",
                )
            ),
        ]
        response = await client.aio.models.generate_content(
            model=settings.gemini_model, contents=contents
        )
        return {
            "status": True,
            "response": response.text,
        }
    except Exception as e:
        return {
            "status": False,
            "message": str(e),
        }


@lru_cache(maxsize=3)
def get_tokenizer(modelName):
    return AutoTokenizer.from_pretrained(modelName)


def tokenizeText(text, modelName):
    tokenizer = get_tokenizer(modelName)
    encoded = tokenizer(text, add_special_tokens=False)
    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"])
    return {
        "tokenizer": modelName,
        "tokens": tokens,
        "token_ids": encoded["input_ids"],
        "token_count": len(encoded["input_ids"]),
    }


async def analyzeTokenization(data):
    try:
        tokenizers = {
            "BPE": "gpt2",
            "WordPiece": "bert-base-multilingual-cased",
            "SentencePiece": "google/mt5-small",
        }
        results = {}
        for algorithm, modelName in tokenizers.items():
            results[algorithm] = await asyncio.to_thread(
                tokenizeText, data.query, modelName
            )
        return {
            "status": True,
            "language": data.language,
            "query_text": data.query,
            "results": results,
        }
    except Exception as e:
        return {"status": False, "message": str(e)}

async def calculateTokenEconomics(inputToken, outputToken, totalToken):
    inputCost = (inputToken * settings.input_price_per_million) / 1000000
    outputCost = (outputToken * settings.output_price_per_million) / 1000000
    totalCost = inputCost + outputCost

    contextWindow = settings.context_window        
    contextUtilization = ((totalToken / contextWindow) * 100 if contextWindow > 0 else None)

    return {
        "usage": {
            "input_tokens": inputToken,
            "output_tokens": outputToken,
            "total_tokens": totalToken,
        },
        "cost": {
            "input_cost": round(inputCost, 8),
            "output_cost": round(outputCost, 8),
            "total_cost": round(totalCost, 8),
            "currency": "USD",
            "pricing_configuration": (settings.input_price_per_million> 0 and settings.output_price_per_million > 0),
        },
        "context": {
            "context_window": contextWindow,
            "utilization_percentage": round(contextUtilization, 2) 
        }
    }
async def getTokenEconomics(db, payload):
    try:
        tokeneconomics_collection = db["tokeneconomics"]
        result = await tokeneconomics_collection.find_one(
            {"userid": payload["userid"]},
            {"_id": 0},
        )
        return {"status": True, "data": result}
    except Exception as e:
        return {"status": False, "message": str(e)}
