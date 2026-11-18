from pydantic import BaseModel, EmailStr


class SignupModel(BaseModel):
    firstname: str
    lastname: str
    email: EmailStr
    password: str
    phone_number: int


class LoginModel(BaseModel):
    email: EmailStr
    password: str
