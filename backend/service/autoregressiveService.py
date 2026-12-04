import torch
import asyncio
import numpy
from functools import lru_cache
from transformers import GPT2Tokenizer, GPT2LMHeadModel

@lru_cache(maxsize=1)
def loadModel():
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()
    model.to("cpu")
    return tokenizer, model

def predictNextToken(data):
    tokenizer, model = loadModel()

    inputs = tokenizer(data.query, return_tensors="pt") #pt - pytorch list
    inputIds = inputs["input_ids"]

    tokenIds = inputIds[0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(tokenIds)

    with torch.inference_mode():
        outputs = model(inputIds)
        logits = outputs.logits[0, -1, :] #logits - Numerical Score
        probabilities = torch.softmax(logits, dim=-1) #Convert numerical score into probabilities
        topProbabilities, topIndices = torch.topk(probabilities, data.top_k)

    predictions = []

    for tokenId, probability in zip(topIndices.tolist(), topProbabilities.tolist()):
        predictions.append({
            "token": tokenizer.decode([tokenId]), 
            "tokenId": tokenId,
            "probability": numpy.round(probability * 100, 2)
            })


    return {
        "status": True,
        "model": "GPT2",
        "query": data.query,
        "topk": data.top_k,
        "tokens": tokens,
        "tokenIds": tokenIds,
        "predictions": predictions
    }

async def analyzeAutoregressive(data):
    try:
        return await asyncio.to_thread(predictNextToken, data)
    except Exception as e:
        return {"status": False, "message": str(e)}