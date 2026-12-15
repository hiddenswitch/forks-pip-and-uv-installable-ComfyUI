import asyncio
from typing import Optional, TypedDict

import jwt
from aiohttp import web


class ComfyJwt(TypedDict, total=False):
    sub: str


def jwt_decode(user_token: str) -> ComfyJwt:
    """Reads a token without checking who issued it. Use only for attribution."""
    return ComfyJwt(**jwt.decode(user_token, algorithms=['HS256', "none"],
                                 options={"verify_signature": False, 'verify_aud': False, 'verify_iss': False}))


def create_identity_middleware(
    jwks_url: Optional[str],
    issuer: Optional[str],
    audience: Optional[str],
    enforce_auth: bool = False,
):
    """
    Sets request["user_id"] to the verified sub of the bearer token (or X-Comfy-Owner when no JWKS is configured).

    With a key set URL or enforce_auth=True, every request except the health check needs a valid user identity.
    """
    if jwks_url is not None and not (issuer and audience):
        raise ValueError("--auth-jwks-url requires --auth-issuer and --auth-audience")
    keys = jwt.PyJWKClient(jwks_url) if jwks_url is not None else None

    async def verified_sub(token: str) -> str:
        key = await asyncio.to_thread(keys.get_signing_key_from_jwt, token)
        return jwt.decode(token, key, algorithms=["RS256", "PS256", "ES256", "EdDSA"], issuer=issuer, audience=audience,
                          options={"require": ["exp", "sub"]})["sub"]

    @web.middleware
    async def identity_middleware(request: web.Request, handler):
        scheme, _, token = request.headers.get("Authorization", "").partition(" ")
        token = token.strip() if scheme.lower() == "bearer" else ""
        request["user_id"] = None
        if keys is None:
            owner_header = request.headers.get("X-Comfy-Owner", "").strip()
            if owner_header:
                request["user_id"] = owner_header
            elif token:
                try:
                    sub = jwt_decode(token).get("sub")
                    request["user_id"] = sub if isinstance(sub, str) and sub.strip() else None
                except jwt.PyJWTError:
                    pass
            if enforce_auth and request.path != "/health" and not request["user_id"]:
                return web.Response(status=401, headers={"WWW-Authenticate": "Bearer"})
        elif request.path != "/health":
            try:
                request["user_id"] = await verified_sub(token)
            except jwt.PyJWKClientConnectionError:
                return web.Response(status=503, reason="token keys are unavailable")
            except jwt.PyJWTError:
                return web.Response(status=401, headers={"WWW-Authenticate": "Bearer"})
        return await handler(request)

    return identity_middleware
