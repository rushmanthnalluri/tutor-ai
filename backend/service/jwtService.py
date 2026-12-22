from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from core.config import settings

security = HTTPBearer()


def generateToken(userid, role):
    now = datetime.now(timezone.utc)
    payload = {
        "userid": userid,
        "role": role,
        "iat": now,
        "exp": now + timedelta(minutes=1440),
    }

    return jwt.encode(payload, settings.jwt_secret, algorithm="HS256")


def validateToken(
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    try:
        return jwt.decode(
            credentials.credentials,
            settings.jwt_secret,
            algorithms=["HS256"],
        )
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
