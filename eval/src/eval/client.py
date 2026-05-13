import os
import asyncio
import logging
import aiohttp
from urllib.parse import urljoin, urlparse, urlunparse
from loguru import logger
from typing import Dict, Optional
from tenacity import (
    RetryError,
    before_sleep_log,
    retry,
    stop_after_attempt,
    wait_exponential,
)

class GeneratorClient:
    url: str
    num_gpus: int

    def __init__(self, url: str) -> None:
        self.url = url

    def generate_tactics(
        self, 
        prompt: str,
        mode: str = "sampling",
        kwargs: Optional[Dict] = None
    ) -> Dict:
        return asyncio.run(self.async_generate_tactics(prompt, mode, kwargs))

    async def async_generate_tactics(
        self, 
        prompt: str,
        mode: str = "sampling",
        kwargs: Optional[Dict] = None
    ) -> Dict:        
        return await self._query(
            "post",
            "/generate_tactics",
            json_data={
                "prompt": prompt,
                "mode": mode,
                "kwargs": kwargs
            }
        )
    
    def get_value(self, prompt: str) -> Dict:
        return asyncio.run(self.async_get_value(prompt))
    
    async def async_get_value(self, prompt: str) -> Dict:
        return await self._query(
            "post",
            "/get_value",
            json_data={
                "prompt": prompt
            }
        )

    async def _query(
        self,
        method: str,
        endpoint: str,
        json_data: dict | None = None,
        n_retries: int = 3,
    ) -> dict:
        """
        One single method for sending all requests, with retry behavior controlled by the caller.

        Args:
            method: The HTTP method to use (e.g., "get", "post").
            endpoint: The endpoint to call.
            json_data: The data to send in the request.
            n_retries: Number of retry attempts.

        Returns:
            response: The response from the server.
        """

        # Create retry decorator with dynamic n_retries
        @retry(
            stop=stop_after_attempt(
                n_retries
            ),  # Dynamic retries based on the caller's argument
            wait=wait_exponential(multiplier=1, min=1, max=10),  # Exponential backoff
            before_sleep=before_sleep_log(
                logger, logging.ERROR
            ),  # Optional logging of each retry
        )
        async def query_with_retries(url):
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
            }

            # Create a session with trust_env set to True
            async with aiohttp.ClientSession(
                trust_env=True, timeout=aiohttp.ClientTimeout(total=1800)
            ) as session:
                async with session.request(
                    method,
                    self._ensure_url_has_scheme(str(urljoin(url, endpoint))),
                    headers=headers,
                    json=json_data,  # Directly send the JSON data
                ) as response:
                    # Get the response body asynchronously and parse it as JSON
                    res = await response.json()

            return res

        # Call the query function with retries
        return await query_with_retries(self.url)

    def _ensure_url_has_scheme(self, url, default_scheme="http"):
        """Ensure URL has a scheme (http/https) prefix.

        Args:
            url (str): The URL to check and potentially modify.
            default_scheme (str, optional): The scheme to add if none exists. Defaults to "http".

        Returns:
            str: URL with a scheme.
        """
        parsed = urlparse(url)
        if not parsed.scheme:
            parsed = urlparse(f"{default_scheme}://{url}")
        return urlunparse(parsed)

    async def _test_connection(self):
        try:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if loop and loop.is_running():
                response = await self._query("get", "/")
            else:
                response = asyncio.run(self._query("get", "/"))
        except RetryError as e:
            raise Exception(f"The server {self.url} cannot be connected:{e}")

        if response.get("status") != "ok":
            raise Exception(
                f"The server {self.url} cannot be available. {response}"
            )