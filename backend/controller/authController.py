from fastapi import APIRouter, Depends, Request

from models.authModel import LoginModel, SignupModel
from service import authService as auth
from service.jwtService import validateToken

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/signup")
async def signup(data: SignupModel, request: Request):
    return await auth.signup(data, request.app.state.db)


@router.post("/login")
async def login(data: LoginModel, request: Request):
    return await auth.login(data, request.app.state.db)


@router.get("/rbac")
async def rbac(request: Request, payload: dict = Depends(validateToken)):
    return await auth.rbac(payload, request.app.state.db)
