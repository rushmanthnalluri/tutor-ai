from datetime import datetime, timezone

from bson import ObjectId

from .jwtService import generateToken


async def signup(data, db):
    email = data.email.strip().lower()
    users_collection = db["users"]

    try:
        user = await users_collection.find_one({"email": email})
        if user:
            raise Exception("User with this email already exist")

        user_data = {
            "firstname": data.firstname,
            "lastname": data.lastname,
            "email": email,
            "phone": data.phone_number,
            "password": data.password,
            "role": "USER",
            "isactive": True,
            "createdat": datetime.now(timezone.utc),
            "updatedat": None,
        }

        await users_collection.insert_one(user_data)

        return {
            "status": True,
            "message": "User signed up successfully",
        }
    except Exception as e:
        return {
            "status": False,
            "message": str(e),
        }


async def login(data, db):
    email = data.email.strip().lower()
    password = data.password.strip()
    users_collection = db["users"]
    menus_collection = db["menus"]

    try:
        user = await users_collection.find_one(
            {
                "email": email,
                "password": password,
                "isactive": True,
            }
        )

        if not user:
            raise Exception("Invalid user or credentials")

        token = generateToken(str(user["_id"]), user["role"])
        user_data = {
            "firstname": user["firstname"],
            "lastname": user["lastname"],
        }
        menus = (
            await menus_collection.find(
                {"roles": user["role"]},
                {"_id": 0, "menu": 1, "path": 1, "icon": 1, "displayorder": 1},
            )
            .sort("displayorder", 1)
            .to_list(length=None)
        )

        return {
            "status": True,
            "message": "Login success",
            "user": user_data,
            "token": token,
            "menus": menus,
        }
    except Exception as e:
        return {
            "status": False,
            "message": str(e),
        }


async def rbac(payload, db):
    users_collection = db["users"]
    menus_collection = db["menus"]

    try:
        user = await users_collection.find_one(
            {"_id": ObjectId(payload["userid"])},
            {"_id": 0, "firstname": 1, "lastname": 1},
        )

        menus = (
            await menus_collection.find(
                {"roles": payload["role"]},
                {"_id": 0, "menu": 1, "path": 1, "icon": 1, "displayorder": 1},
            )
            .sort("displayorder", 1)
            .to_list(length=None)
        )

        return {
            "status": True,
            "user": user,
            "menus": menus,
        }
    except Exception as e:
        return {
            "status": False,
            "message": str(e),
        }
