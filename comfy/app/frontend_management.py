from __future__ import annotations

import argparse
import importlib.metadata
import importlib.resources
import logging
import os
import re
import tempfile
import zipfile
from dataclasses import dataclass
from functools import cached_property
from itertools import islice
from pathlib import Path
from typing import Dict, Iterator, TypedDict, Optional

import requests
from aiohttp import web
from typing_extensions import NotRequired

RELEASES_PER_PAGE = 30
from ..cli_args import DEFAULT_VERSION_STRING
from ..cmd.folder_paths import add_model_folder_path

logger = logging.getLogger(__name__)
REQUEST_TIMEOUT = 10  # seconds


def check_frontend_version():
    """the thing this does makes no sense, so it got cut"""
    return None


def frontend_install_warning_message() -> str:
    """the end user never needs to be messaged this"""
    return ""


class Asset(TypedDict):
    url: str


class Release(TypedDict):
    id: int
    tag_name: str
    name: str
    prerelease: bool
    created_at: str
    published_at: str
    body: str
    assets: NotRequired[list[Asset]]


def _has_frontend(release: Release) -> bool:
    return any(asset["name"] == "dist.zip" for asset in release.get("assets", []))


@dataclass
class FrontEndProvider:
    owner: str
    repo: str

    @property
    def folder_name(self) -> str:
        return f"{self.owner}_{self.repo}"

    @property
    def release_url(self) -> str:
        return f"https://api.github.com/repos/{self.owner}/{self.repo}/releases"

    def iter_releases(self) -> Iterator[Release]:
        """Yield releases newest first, fetching the next page only when the caller needs it."""
        api_url = self.release_url
        while api_url:
            response = requests.get(api_url, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()  # Raises an HTTPError if the response was an error
            yield from response.json()
            # GitHub uses the Link header to provide pagination links. Check if it exists and update api_url accordingly.
            if "next" in response.links:
                api_url = response.links["next"]["url"]
            else:
                api_url = None

    @cached_property
    def all_releases(self) -> list[Release]:
        return list(self.iter_releases())

    @cached_property
    def latest_release(self) -> Release:
        latest_release_url = f"{self.release_url}/latest"
        response = requests.get(latest_release_url, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()  # Raises an HTTPError if the response was an error
        return response.json()

    @cached_property
    def latest_prerelease(self) -> Release:
        """Get the latest pre-release version - even if it's older than the latest release"""
        # GitHub returns releases in reverse chronological order, so the first usable pre-release is
        # the latest. A pre-release without dist.zip has no frontend to install (some hold only
        # screenshots). Look only at the newest page: each page is one request against the 60/hour
        # unauthenticated GitHub API limit, and anything older is not a useful pre-release.
        # Reuse the full list if a caller already fetched it (cached_property stores it on the instance).
        releases = self.__dict__.get("all_releases")
        if releases is None:
            releases = self.iter_releases()
        recent = islice(releases, RELEASES_PER_PAGE)
        release = next((release for release in recent if release["prerelease"] and _has_frontend(release)), None)

        if release is None:
            raise ValueError(f"No usable pre-release in the {RELEASES_PER_PAGE} newest releases")

        return release

    def get_release(self, version: str) -> Release:
        if version == "latest":
            return self.latest_release
        elif version == "prerelease":
            return self.latest_prerelease
        else:
            tags = [version] if version.startswith("v") else [f"v{version}", version]
            for tag in tags:
                response = requests.get(f"{self.release_url}/tags/{tag}", timeout=REQUEST_TIMEOUT)
                if response.status_code == 404:
                    continue
                response.raise_for_status()
                return response.json()
            raise ValueError(f"Version {version} not found in {self.owner}/{self.repo} releases")


def download_release_asset_zip(release: Release, destination_path: str) -> None:
    """Download dist.zip from github release."""
    asset_url = None
    for asset in release.get("assets", []):
        if asset["name"] == "dist.zip":
            asset_url = asset["url"]
            break

    if not asset_url:
        raise ValueError("dist.zip not found in the release assets")

    # Use a temporary file to download the zip content
    with tempfile.TemporaryFile() as tmp_file:
        headers = {"Accept": "application/octet-stream"}
        response = requests.get(
            asset_url, headers=headers, allow_redirects=True, timeout=REQUEST_TIMEOUT
        )
        response.raise_for_status()  # Ensure we got a successful response

        # Write the content to the temporary file
        tmp_file.write(response.content)

        # Go back to the beginning of the temporary file
        tmp_file.seek(0)

        # Extract the zip file content to the destination path
        with zipfile.ZipFile(tmp_file, "r") as zip_ref:
            zip_ref.extractall(destination_path)


class FrontendManager:
    CUSTOM_FRONTENDS_ROOT = add_model_folder_path("web_custom_versions", extensions=set())

    @classmethod
    def get_required_frontend_version(cls) -> str:
        """Get the required frontend package version."""
        try:
            # this isn't used the way it says
            return importlib.metadata.version("comfyui_frontend_package")
        except Exception as exc_info:
            logger.debug("Falling back to bundled frontend version after metadata lookup failure: %s", exc_info)
            return "1.39.19"

    @classmethod
    def get_installed_templates_version(cls) -> str:
        """Get the currently installed workflow templates package version."""
        try:
            templates_version_str = importlib.metadata.version("comfyui-workflow-templates")
            return templates_version_str
        except Exception:
            return ""

    @classmethod
    def get_required_templates_version(cls) -> str:
        # returns a stub, since this isn't a helpful check in this environment
        return "0.9.18"

    @classmethod
    def _package_frontend_path(cls) -> Optional[str]:
        """The frontend bundled in comfyui-frontend-package, or None if the package can't be imported."""
        try:
            import comfyui_frontend_package
        except ImportError:
            return None
        return str(importlib.resources.files(comfyui_frontend_package) / "static")

    @classmethod
    def default_frontend_path(cls) -> str:
        path = cls._package_frontend_path()
        if path is None:
            logger.error("comfyui-frontend-package is not installed.")
            return ""
        return path

    @classmethod
    def serves_bundled(cls, web_root: str) -> bool:
        """Whether web_root is the frontend bundled in comfyui-frontend-package."""
        try:
            package_path = cls._package_frontend_path()
        except Exception:  # a broken install can raise anything on import
            logging.warning("Could not import comfyui-frontend-package to identify the served frontend.", exc_info=True)
            return False
        return package_path is not None and web_root == package_path

    @classmethod
    def served_version(cls, web_root: str) -> Optional[str]:
        """The version of the official frontend at web_root, or None if it isn't one we can identify."""
        path = Path(web_root)
        if path.parent.parent == Path(cls.CUSTOM_FRONTENDS_ROOT):
            return path.name if path.parent.name.lower() == "comfy-org_comfyui_frontend" else None
        if not cls.serves_bundled(web_root):
            return None
        try:
            return importlib.metadata.version("comfyui-frontend-package")
        except importlib.metadata.PackageNotFoundError:
            return None
        except Exception as e:  # unreadable metadata: report it, but an unknown version must not stop startup
            logging.warning(f"Could not read the comfyui-frontend-package version: {e}")
            return None

    @classmethod
    def template_asset_map(cls) -> Optional[Dict[str, str]]:
        """Return a mapping of template asset names to their absolute paths."""
        try:
            from comfyui_workflow_templates import (
                get_asset_path,
                iter_templates,
            )
        except ImportError:
            logger.error(
                f"comfyui-workflow-templates is not installed. {frontend_install_warning_message()}"
            )
            return None

        try:
            template_entries = list(iter_templates())
        except Exception as exc:
            logger.error(f"Failed to enumerate workflow templates: {exc}")
            return None

        asset_map: Dict[str, str] = {}
        for entry in template_entries:
            for asset in entry.assets:
                try:
                    asset_map[asset.filename] = get_asset_path(
                        entry.template_id, asset.filename
                    )
                except FileNotFoundError:
                    continue
                except Exception as exc:
                    logger.error(f"Failed to resolve template asset paths: {exc}")
                    return None

        if not asset_map:
            logger.error("No workflow template assets found. Did the packages install correctly?")
            return None

        return asset_map

    @classmethod
    def legacy_templates_path(cls) -> Optional[str]:
        """Return the legacy templates directory shipped inside the meta package."""
        try:
            import comfyui_workflow_templates

            return str(
                importlib.resources.files(comfyui_workflow_templates) / "templates"
            )
        except ImportError:
            # we're not blind
            logger.error("comfyui-workflow-templates is not installed.")
            return ""

    @classmethod
    def embedded_docs_path(cls) -> str:
        """Get the path to embedded documentation"""
        try:
            import comfyui_embedded_docs

            return str(
                importlib.resources.files(comfyui_embedded_docs) / "docs"
            )
        except ImportError:
            logger.info("comfyui-embedded-docs package not found")
            return None

    @classmethod
    def parse_version_string(cls, value: str) -> tuple[str, str, str]:
        """
        Args:
            value (str): The version string to parse.

        Returns:
            tuple[str, str]: A tuple containing provider name and version.

        Raises:
            argparse.ArgumentTypeError: If the version string is invalid.
        """
        VERSION_PATTERN = r"^([a-zA-Z0-9][a-zA-Z0-9-]{0,38})/([a-zA-Z0-9_.-]+)@(v?\d+\.\d+\.\d+[-._a-zA-Z0-9]*|latest|prerelease)$"
        match_result = re.match(VERSION_PATTERN, value)
        if match_result is None:
            raise argparse.ArgumentTypeError(f"Invalid version string: {value}")

        return match_result.group(1), match_result.group(2), match_result.group(3)

    @classmethod
    def init_frontend_unsafe(
            cls, version_string: str, provider: Optional[FrontEndProvider] = None
    ) -> str:
        """
        Initializes the frontend for the specified version.

        Args:
            version_string (str): The version string.
            provider (FrontEndProvider, optional): The provider to use. Defaults to None.

        Returns:
            str: The path to the initialized frontend.

        Raises:
            Exception: If there is an error during the initialization process.
            main error source might be request timeout or invalid URL.
        """
        if version_string == DEFAULT_VERSION_STRING:
            check_frontend_version()
            return cls.default_frontend_path()

        repo_owner, repo_name, version = cls.parse_version_string(version_string)

        if version not in ("latest", "prerelease"):
            expected_path = str(
                Path(cls.CUSTOM_FRONTENDS_ROOT)
                / f"{repo_owner}_{repo_name}"
                / version.lstrip("v")
            )
            if os.path.exists(expected_path):
                logger.info(
                    f"Using existing copy of specific frontend version tag: {repo_owner}/{repo_name}@{version}"
                )
                return expected_path

        logger.info(
            f"Initializing frontend: {repo_owner}/{repo_name}@{version}, requesting version details from GitHub..."
        )

        provider = provider or FrontEndProvider(repo_owner, repo_name)
        release = provider.get_release(version)

        semantic_version = release["tag_name"].lstrip("v")
        web_root = str(
            Path(cls.CUSTOM_FRONTENDS_ROOT) / provider.folder_name / semantic_version
        )
        if not os.path.exists(web_root):
            try:
                os.makedirs(web_root, exist_ok=True)
                logger.info(
                    "Downloading frontend(%s) version(%s) to (%s)",
                    provider.folder_name,
                    semantic_version,
                    web_root,
                )
                logger.debug(release)
                download_release_asset_zip(release, destination_path=web_root)
            finally:
                # Clean up the directory if it is empty, i.e. the download failed
                if not os.listdir(web_root):
                    os.rmdir(web_root)

        return web_root

    @classmethod
    def init_frontend(cls, version_string: str) -> str:
        """
        Initializes the frontend with the specified version string.

        Args:
            version_string (str): The version string to initialize the frontend with.

        Returns:
            str: The path of the initialized frontend.
        """
        try:
            return cls.init_frontend_unsafe(version_string)
        except Exception as e:
            logger.error("Failed to initialize frontend: %s", e)
            logger.info("Falling back to the default frontend.")
            check_frontend_version()
            return cls.default_frontend_path()

    @classmethod
    def template_asset_handler(cls):
        assets = cls.template_asset_map()
        if not assets:
            return None

        async def serve_template(request: web.Request) -> web.StreamResponse:
            rel_path = request.match_info.get("path", "")
            target = assets.get(rel_path)
            if target is None:
                raise web.HTTPNotFound()
            return web.FileResponse(target)

        return serve_template
