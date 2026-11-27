from google import genai
from google.genai import types

from core.config import settings

client = genai.Client(api_key=settings.gemini_api_key)


async def generateResponse(data):
    try:
        prompt = f"""
        Your answer will be in the mentioned language: {data.language}
        Question: {data.query}
        """
        response = await client.aio.models.generate_content(
            model=settings.gemini_model, contents=prompt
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
