import torch
import asyncio
from functools import lru_cache
from transformers import AutoTokenizer, AutoModel
from service import autoregressiveService as autoregressive

@lru_cache(maxsize=1)
def loadBERTModel():
    model = AutoModel.from_pretrained("bert-base-uncased")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model.eval()
    model.to("cpu")
    return tokenizer, model

def analyzeBERT(data):
    tokenizer, model = loadBERTModel()
    inputs = tokenizer(data.query, return_tensors="pt")
    inputIds = inputs["input_ids"]
    tokenIds = inputIds[0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(tokenIds)

    positionIds = torch.arange(inputIds.shape[1]).unsqueeze(0)

    with torch.inference_mode():
        #1. Token Embeddings
        tokenEmbeddings = model.embeddings.word_embeddings(inputIds)

        #2. Positional Embeddings
        positionalEmbeddinds = model.embeddings.position_embeddings(
            positionIds)

        #3. Segment Embeddings
        segmentEmbeddings = model.embeddings.token_type_embeddings(
            inputs["token_type_ids"])

        #4. Combined Embeddings
        cominedEmbeddings = model.embeddings.LayerNorm(
            tokenEmbeddings + positionalEmbeddinds + segmentEmbeddings
        )

        #5. BERT Encoder Output (Contextual Embeddings)
        #outputs = model(**inputs)
        outputs = model(inputIds)

        contextualEmbeddings = outputs.last_hidden_state

    results = []

    for i, token in enumerate(tokens):
        results.append({
            "token": token,
            "tokenId": tokenIds[i],
            "positionId": positionIds[0][i].item(),
            # "segmentId": inputIds["token_type_ids"][0][i].item(),
            "tokenEmbeddings": tokenEmbeddings[0][i][:5].tolist(),
            "positionalEmbeddings": positionalEmbeddinds[0][i][:5].tolist(),
            "segmentEmbeddings": segmentEmbeddings[0][i][:5].tolist(),
            "contextualEmbeddings": contextualEmbeddings[0][i][:5].tolist()
        })

    return{
        "status": True,
        "model": "BERT",
        "query": data.query,
        "nooftokens": len(tokens),
        "hiddensize": model.config.hidden_size,
        "outputshape": list(contextualEmbeddings.shape),
        "results": results
    }

async def analyzeBERTEncoder(data):
    try:
        return await asyncio.to_thread(analyzeBERT, data)
    except Exception as e:
        return {"status": False,
                 "message": str(e)
                 }
async def analyzeT5(data):
    try:
        return await asyncio.to_thread(autoregressive.T5, data)
    except Exception as e:
        return {"status": False,
                 "message": str(e)
                 }
