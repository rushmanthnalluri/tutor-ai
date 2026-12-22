from .authController import router as AuthRouter
from .geminiaiController import router as GeminiAIRouter
from .autoregressiveContoller import router as AutoregressiveRouter
from .transformerController import router as TransformerRouter
from .embeddingController import router as embeddingRouter
from .ingestionController import router as ingestionRouter

__all__ = [
    "AuthRouter", "GeminiAIRouter", "AutoregressiveRouter",
    "TransformerRouter", "embeddingRouter", "ingestionRouter",
]
