#!/usr/bin/env sh
# Installation steps of windows_cuda.Dockerfile; each step is one image layer.
set -eux

download() {
  curl -fsSL --retry 5 -o "$3" "$1"
  echo "$2  $3" | sha256sum -c -
}

# Microsoft replaces these installers in place, so check who signed them.
download_signed() {
  curl -fsSL --retry 5 -o "$2" "$1"
  powershell -NoProfile -Command "\$s = Get-AuthenticodeSignature '$2'; if (\$s.Status -ne 'Valid' -or \$s.SignerCertificate.Subject -notmatch 'O=Microsoft Corporation') { throw \$s.Status }"
}

# 3010 means installed, restart pending.
install() {
  "$@" || [ $? -eq 3010 ]
}

system() {
  reg add 'HKLM\SYSTEM\CurrentControlSet\Control\FileSystem' /v LongPathsEnabled /t REG_DWORD /d 1 /f
  mkdir -p C:/bin
  C:/busybox64.exe --install C:/bin

  download https://github.com/git-for-windows/git/releases/download/v2.56.1.windows.2/MinGit-2.56.1.2-busybox-64-bit.zip \
    5384d777e7254568dc79a137e7d04e2b6070076af399d574bff06c3f3ffa53f0 git.zip
  mkdir -p 'C:/Program Files/Git'
  unzip -q git.zip -d 'C:/Program Files/Git'
  # MinGit's system configuration includes itself when installed here.
  sed -i '/path = C:\/Program Files.*\/Git\/etc\/gitconfig/d' 'C:/Program Files/Git/etc/gitconfig'
  git config --system core.longpaths true

  download https://github.com/astral-sh/uv/releases/download/0.12.2/uv-x86_64-pc-windows-msvc.zip \
    01442d8ce5c7124151a73e697c836d252c6da853c18c73206d3cc4c2378a91d2 uv.zip
  unzip -q uv.zip -d C:/bin

  download_signed https://aka.ms/vs/17/release/vc_redist.x64.exe vc_redist.x64.exe
  install ./vc_redist.x64.exe /install /quiet /norestart
  rm -f git.zip uv.zip vc_redist.x64.exe
  git --version
  uv --version
}

# Triton and torch.compile build native code while ComfyUI runs.
compiler() {
  download_signed https://aka.ms/vs/17/release/vs_buildtools.exe vs_buildtools.exe
  install ./vs_buildtools.exe --quiet --wait --norestart --nocache \
    --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended
  # The installer's services still hold some of their logs open.
  rm -rf vs_buildtools.exe 'C:/ProgramData/Package Cache' C:/Users/ContainerAdministrator/AppData/Local/Temp/* || true
  test -f 'C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvarsall.bat'
}

torch() {
  uv venv --python 3.14.7 C:/venv
  # WMI takes about 80 seconds per interpreter in a Windows container. Use
  # platform's native Windows version lookup instead.
  echo 'import platform; platform._wmi = None' > C:/venv/Lib/site-packages/comfy_windows_container_platform.pth
  # The lock pins torch's dependencies. Replacing a package in a later layer can
  # leave its folder with a different case, such as pil for PIL, and Windows
  # Python will not import it.
  uv pip install --no-deps "torch==2.14.1+cu130" "torchvision==0.29.1+cu130" "torchaudio==2.11.0+cu130" \
    --index-url https://download.pytorch.org/whl/cu130
}

dependencies() {
  lock=pylock.windows-py314.toml
  if [ -n "${PACKAGE_CACHE:-}" ]; then
    sed -i "s|https://files.pythonhosted.org/packages/|${PACKAGE_CACHE%/}/pypi/packages/|g" "$lock"
  fi
  uv pip install "setuptools==84.0.0"
  uv pip install --no-build-isolation -r "$lock"
  rm "$lock"
  python -c 'import torch; assert torch.__version__ == "2.14.1+cu130", torch.__version__'
}

stable_abi() {
  uv pip install --no-deps "triton-windows==3.8.0.post29"
  uv pip install --no-deps "sageattention==2.2.0.post1+cu130" --index-url https://appmana.github.io/forks-sageattention-stable-abi/cu130
  uv pip install --no-deps "nunchaku==1.3.0.dev20260717+cu130" --index-url https://appmana.github.io/forks-nunchaku-stable-abi/cu130
  uv pip install --no-deps -r custom_nodes_stable_abi_requirements.txt --extra-index-url https://nodes.appmana.com/simple
}

comfyui() {
  uv pip install --no-deps .
  python -c 'import torch, torchvision, torchaudio, PIL, triton, sageattention, cv2; print(torch.__version__, torch.version.cuda)'
}

"$1"
