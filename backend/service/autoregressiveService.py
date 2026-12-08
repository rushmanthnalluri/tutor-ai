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
        #Attention Mechanism - Self Attention
def selfAttentionMechanism(data):
    tokenizer, model = loadModel() ##
    inputs = tokenizer(data.query, return_tensors="pt") #return pt - pytorch list
    inputIds = inputs["input_ids"]

    tokenIds = inputIds[0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(tokenIds)

    with torch.inference_mode():
        #Token Embeddings and Positional Embeddings
        tokenEmbeddings = model.transformer.wte(inputIds) ##Word Token Embeddings
        positionalEmbeddings = model.transformer.wpe(
            torch.arange(inputIds.size(1), device=inputIds.device).unsqueeze(0)) #Word Positional Embeddings
        combinedEmbeddings = tokenEmbeddings + positionalEmbeddings #Hidden State Embeddings

        #Transfomer Block - Self Attention Mechanism
        transformerBlock = model.transformer.h[0] #First Transformer Block

        #Normalization Layer
        normalizedEmbeddings = transformerBlock.ln_1(combinedEmbeddings)

        #QKV - Query, Key, Value
        qkv = transformerBlock.attn.c_attn(normalizedEmbeddings)

        #Split QKV into Query, Key, Value
        query, key, value = qkv.split(model.config.n_embd, dim=2)

        #Calculate Attention Scores
        attentionScores = torch.matmul(query, key.transpose(-2, -1))
    return{
        "status": True,
        "model": "GPT2",
        "query": data.query,
        "tokens": tokens,
        "tokenIds": tokenIds,
        "embeddings": {
            "tokenEmbeddingShape": list(tokenEmbeddings.shape),
            "positionalEmbeddingShape": list(positionalEmbeddings.shape),
            "combinedEmbeddingShape": list(combinedEmbeddings.shape),
        },
        "attention":{
            "queryShape": list(query.shape),
            "keyShape": list(key.shape),
            "valueShape": list(value.shape),
            "queryPreview": query[0, :8, :8].tolist(),
            "keyPreview": key[0, :8, :8].tolist(),
            "valuePreview": value[0, :8, :8].tolist(),
            "attentionScoreShape": list(attentionScores.shape),
            "attentionScoresPreview": attentionScores[0].tolist()
        }
    }
async def analyzeSelfAttention(data):
    try:
        return await asyncio.to_thread(selfAttentionMechanism, data)
    except Exception as e:
        return {"status": False, "message": str(e)}