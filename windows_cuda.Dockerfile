# escape=`
# Windows container images must share the Windows Server 2022 build of the host.
ARG GRAPHICS_IMAGE=mcr.microsoft.com/windows/server:ltsc2022@sha256:93adeed1829da253ce765d5588938ee522039fdba965194c0c2105fce14976a8
ARG CORE_IMAGE=mcr.microsoft.com/windows/servercore:ltsc2022-KB5022842@sha256:5662262ca25622f4f8ad593481dd58dea47713bce5e6c9fdef9089a92e7c75b1
FROM ${GRAPHICS_IMAGE} AS graphics

FROM ${CORE_IMAGE}
USER ContainerAdministrator

# Server Core omits the graphics and media libraries that OpenCV, PyAV, and
# OpenGL nodes link against.
COPY --from=graphics C:/Windows/System32/opengl32.dll C:/Windows/System32/opengl32.dll
COPY --from=graphics C:/Windows/System32/glu32.dll C:/Windows/System32/glu32.dll
COPY --from=graphics C:/Windows/System32/d3d10warp.dll C:/Windows/System32/d3d10warp.dll
COPY --from=graphics C:/Windows/System32/D3DSCache.dll C:/Windows/System32/D3DSCache.dll
COPY --from=graphics C:/Windows/System32/dsound.dll C:/Windows/System32/dsound.dll
COPY --from=graphics C:/Windows/System32/dxva2.dll C:/Windows/System32/dxva2.dll
COPY --from=graphics C:/Windows/System32/avicap32.dll C:/Windows/System32/avicap32.dll
COPY --from=graphics C:/Windows/System32/avrt.dll C:/Windows/System32/avrt.dll
COPY --from=graphics C:/Windows/System32/mf.dll C:/Windows/System32/mf.dll
COPY --from=graphics C:/Windows/System32/mfplat.dll C:/Windows/System32/mfplat.dll
COPY --from=graphics C:/Windows/System32/mfreadwrite.dll C:/Windows/System32/mfreadwrite.dll
COPY --from=graphics C:/Windows/System32/msdmo.dll C:/Windows/System32/msdmo.dll
COPY --from=graphics C:/Windows/System32/msvfw32.dll C:/Windows/System32/msvfw32.dll
COPY --from=graphics C:/Windows/System32/ResourcePolicyClient.dll C:/Windows/System32/ResourcePolicyClient.dll

ADD --checksum=sha256:36b266923fc5765b42f5f981319f39568498fba60b53ccf26e8fc1e575e2a9a9 `
    https://frippery.org/files/busybox/busybox-w64u-FRP-6354-g5f09fb446.exe C:/busybox64.exe
SHELL ["C:/busybox64.exe", "sh", "-Xc"]

ENV LANG=C.UTF-8 `
    PATH="C:\venv\Scripts;C:\bin;C:\Windows\system32;C:\Windows;C:\Windows\System32\Wbem;C:\Windows\System32\WindowsPowerShell\v1.0;C:\Program Files\Git\cmd" `
    SAM2_BUILD_CUDA=0 `
    UV_CACHE_DIR=C:/uv-cache `
    UV_COMPILE_BYTECODE=1 `
    UV_HTTP_RETRIES=10 `
    UV_HTTP_TIMEOUT=120 `
    UV_LINK_MODE=copy `
    UV_PYTHON=C:/venv/Scripts/python.exe `
    UV_PYTHON_INSTALL_DIR=C:/python

WORKDIR C:/install
COPY ci/install-windows.sh ./
RUN "sh install-windows.sh system"
RUN "sh install-windows.sh compiler"
RUN --mount=type=cache,target=C:/uv-cache,sharing=locked "sh install-windows.sh torch"

COPY ci/locks/pylock.windows-py314.toml tests/custom_nodes_stable_abi_requirements.txt ./
# The optional package_cache secret is the base URL of a pull-through cache
# for PyPI. Every wheel is checked against the hash in the lock either way.
RUN --mount=type=cache,target=C:/uv-cache,sharing=locked --mount=type=secret,id=package_cache,env=PACKAGE_CACHE "sh install-windows.sh dependencies"
RUN --mount=type=cache,target=C:/uv-cache,sharing=locked "sh install-windows.sh stable_abi"

COPY .github/scripts/enable-graphics-apis.ps1 C:/enable-graphics-apis.ps1
WORKDIR C:/workspace/src
COPY . .
RUN --mount=type=cache,target=C:/uv-cache,sharing=locked "sh C:/install/install-windows.sh comfyui"

EXPOSE 8188
# The NVIDIA driver is mounted from the host when the container starts. Run with
# --isolation process --device class/5B45201D-F2F2-4F3B-85BB-30FF1F953599
CMD ["C:/busybox64.exe", "sh", "-c", "powershell -NoProfile -ExecutionPolicy Bypass -File C:/enable-graphics-apis.ps1 && exec python -m comfy.cmd.main --listen --use-sage-attention --reserve-vram=0 --logging-level=INFO --enable-cors"]
