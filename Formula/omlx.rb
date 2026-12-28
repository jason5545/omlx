class Omlx < Formula
  desc "LLM inference server optimized for Apple Silicon"
  homepage "https://github.com/jason5545/omlx"
  url "https://github.com/jundot/omlx/archive/refs/tags/v0.8.9.tar.gz"
  sha256 "ba9f37369862fd60eab4e24ddc1f3a1c9c37216d5fe484a6d1c08e956f9b48da"
  license "Apache-2.0"

  head "https://github.com/jason5545/omlx.git", branch: "main"

  option "with-custom-kernel",
         "Build native custom kernels for oQH, Bonsai, GLM-5.2, MiniMax M3 and Qwen3.5/3.6/4 acceleration"
  option "with-grammar", "Install xgrammar for structured output (requires torch, ~2GB)"

  depends_on "rust" => :build
  # Homebrew: builds use the CLT SDK unless Xcode is required, and mlx links Xcode SDK frameworks (#6566).
  depends_on xcode: :build if build.with?("custom-kernel")
  depends_on arch: :arm64
  depends_on macos: :sequoia
  depends_on "python@3.11"

  # macOS 27 beta's `strip` corrupts dynamic offsets in Mach-O libraries
  # (llvm/llvm-project#203678). Skip Homebrew's post-install clean pass over
  # the venv so it never runs `strip` on the compiled dylibs.
  on_macos do
    skip_clean "libexec" if MacOS.version >= "27"
  end

  # Homebrew: rewriting the @rpath dylib ID of a prebuilt wheel without header room fails the install (#6557).
  preserve_rpath

  # Kokoro's English G2P path uses misaki + spaCy. Bundle the spaCy
  # language model so the first TTS request does not download into the
  # Homebrew venv at runtime.
  resource "en-core-web-sm" do
    url "https://github.com/explosion/spacy-models/releases/download/" \
        "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
    sha256 "1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85"
  end

  service do
    run [opt_bin/"omlx", "serve"]
    keep_alive true
    working_dir var
    process_type :interactive
    log_path var/"log/omlx.log"
    error_log_path var/"log/omlx.log"
    # launchd KeepAlive respawns the process, so it is a supervisor in the
    # sense /admin/api/server/restart expects: declare it so the dashboard
    # restart button works under `brew services` instead of returning 503.
    environment_variables PATH:            std_service_path_env,
                          OMLX_SUPERVISED: "launchd"
  end

  def install
    confirm_install_without_custom_kernel if build.without?("custom-kernel") && !any_version_installed?

    # Create venv with pip so dependency resolution works properly
    system "python3.11", "-m", "venv", libexec

    # Build native extensions from source with headerpad so Homebrew can
    # rewrite Mach-O install names to absolute Cellar/opt paths. Rust/maturin
    # extension builds (cohere_melody) need the linker flag via RUSTFLAGS;
    # C/C++ extension builds use LDFLAGS.
    ENV.append "LDFLAGS", "-Wl,-headerpad_max_install_names"
    ENV.append "RUSTFLAGS", "-C link-arg=-Wl,-headerpad_max_install_names"

    no_binary = "cohere_melody,pydantic-core,rpds-py,tiktoken"
    pip_flags = []
    if MacOS.version >= "27"
      # macOS 27's dyld requires the LC_SYMTAB string pool to start on an
      # 8-byte boundary; prebuilt Rust wheels aligned to 4 bytes fail dlopen
      # with "mis-aligned LINKEDIT string pool". Build them from source, and
      # keep Cargo/maturin's release stripping off so the beta's broken
      # `strip` (llvm/llvm-project#203678) never touches the fresh dylibs.
      no_binary += ",tokenizers"
      ENV["CARGO_PROFILE_RELEASE_STRIP"] = "false"
      ENV["MATURIN_STRIP"] = "false"
      # Pip reuses locally built wheels even under --no-binary, so a wheel
      # cached before the strip guards existed stays corrupted. Bypass the
      # cache entirely.
      pip_flags << "--no-cache-dir"
    end

    # Every pip step must share these flags; a later step without --no-binary
    # can clobber a source-built package with a prebuilt wheel that fails
    # dlopen on macOS 27 (#2110).
    pip_install = [libexec/"bin/pip", "install", *pip_flags, "--no-binary", no_binary]

    if build.with?("custom-kernel")
      # Execute the compiler rather than looking for it. `xcrun -f metal` only
      # asks whether a file named `metal` is on the search path, and since Xcode
      # 26 that file is a shim that forwards to the separately downloaded Metal
      # toolchain. The shim is present whether or not the toolchain behind it is
      # usable, so the lookup succeeds and the build then fails much later with
      # an opaque CMake error in the metallib targets. Running the compiler is
      # the only check that agrees with whether the build will work.
      unless quiet_system("/usr/bin/xcrun", "metal", "--version")
        odie <<~EOS
          --with-custom-kernel requires the Metal compiler, but `xcrun metal --version` failed.
          It ships with full Xcode, and on current Xcode versions is a separate component:

            xcodebuild -downloadComponent MetalToolchain

          If the component is already installed, a stale xcrun lookup cache causes this
          same failure and is worth clearing first, because it costs nothing:

            rm -f "${TMPDIR:-/tmp}/xcrun_db"

          Otherwise install omlx without the custom kernels: brew install jundot/omlx/omlx
        EOS
      end

      # Each kernel package keeps its sources in <package>/csrc; the package
      # list comes from the tarball itself so any release layout builds.
      if (buildpath/"omlx/custom_kernels").glob("*/csrc").none?(&:directory?)
        odie "--with-custom-kernel requires oMLX custom kernel sources; use --HEAD or a release that includes them"
      end

      ENV["OMLX_WITH_CUSTOM_KERNEL"] = "1"
      # Pin CMake to the venv's Python; its default discovery can pick a
      # newer unlinked system Python instead. setup.py forwards CMAKE_ARGS
      # to the kernel builds.
      ENV.append "CMAKE_ARGS", "-DPython_EXECUTABLE=#{libexec}/bin/python"
    end

    # [audio] is the only source of mlx-audio and of the Kokoro G2P stack
    # (misaki, spaCy) that the spaCy model check below needs. [cluster] adds
    # zeroconf, the only way the Cluster tab finds NVIDIA prefill helpers.
    extras = build.with?("grammar") ? "audio,cluster,grammar" : "audio,cluster"
    install_spec = "#{buildpath}[#{extras}]"
    system(*pip_install, install_spec)

    if build.with?("custom-kernel")
      # Run from libexec so buildpath's raw omlx/ source tree doesn't shadow
      # the compiled package in the venv's site-packages.
      Dir.chdir(libexec) do
        verify_custom_kernels(libexec/"bin/python")
      end
    end

    # Install the spaCy English model required by misaki for Kokoro TTS.
    # Homebrew's cached resource path is hash-prefixed, which pip rejects
    # as an invalid wheel filename. Copy it back to the canonical basename.
    spacy_model_wheel = buildpath/"en_core_web_sm-3.8.0-py3-none-any.whl"
    cp resource("en-core-web-sm").cached_download, spacy_model_wheel
    system libexec/"bin/pip", "install", "--no-deps",
           spacy_model_wheel
    system libexec/"bin/python", "-c",
           "import spacy; spacy.load('en_core_web_sm')"

    # jang-tools serves JANG mixed-precision bundles; omlx routes them via
    # omlx.patches.jang_load. This release postdates the DMG layer's
    # exclude-newer cutoff, so install it explicitly.
    system(*pip_install, "jang[mlx]>=2.5.47")

    bin.install_symlink Dir[libexec/"bin/omlx"]
  end

  # Both fixups below must run after Homebrew's post-install "Cleaning" step,
  # which rewrites Mach-O install names and removes dist-info/RECORD files.
  # Keep this declarative so Homebrew can run it from the formula's JSON API.
  post_install_steps do
    run "/bin/sh", args: ["-euc", <<~SH], writable_paths: ["."], writable_base: :prefix
      python="{{prefix}}/libexec/bin/python"
      site="$($python -c 'import site; print(site.getsitepackages()[0])')"

      # xgrammar's arm64 wheel omits the tvm_ffi rpath and RECORD entry.
      dylib="$site/xgrammar/libxgrammar_bindings.dylib"
      if [ -f "$dylib" ]; then
        tvmlib="$($python -c 'import os, tvm_ffi; print(os.path.join(os.path.dirname(tvm_ffi.__file__), "lib"))')"
        if ! /usr/bin/otool -l "$dylib" | /usr/bin/grep -Fq "$tvmlib"; then
          /usr/bin/install_name_tool -add_rpath "$tvmlib" "$dylib"
          /usr/bin/codesign --force --sign - "$dylib"
        fi
        dist_dir=$(/usr/bin/find "$site" -maxdepth 1 -type d -name 'xgrammar-*.dist-info' -print -quit)
        test -n "$dist_dir"
        record="$dist_dir/RECORD"
        if ! /usr/bin/grep -Fq 'xgrammar/libxgrammar_bindings.dylib' "$record" 2>/dev/null; then
          /usr/bin/printf '%s\\n' 'xgrammar/libxgrammar_bindings.dylib,,' >> "$record"
        fi
        "$python" -c 'import xgrammar; print("xgrammar import OK")'
      fi

      # Custom kernels need the final mlx library rpath after Homebrew cleaning.
      kernel_root="$site/omlx/custom_kernels"
      if [ -d "$kernel_root" ]; then
        mlx_lib="$($python -c 'import os, mlx.core; print(os.path.join(os.path.dirname(mlx.core.__file__), "lib"))')"
        for lib in "$kernel_root"/*/_ext*.so "$kernel_root"/*/lib*_kernel_ops.dylib; do
          [ -f "$lib" ] || continue
          if ! /usr/bin/otool -l "$lib" | /usr/bin/grep -Fq "$mlx_lib"; then
            /usr/bin/install_name_tool -add_rpath "$mlx_lib" "$lib"
            /usr/bin/codesign --force --sign - "$lib"
          fi
        done
      fi
    SH
  end

  def caveats
    return if build.with?("custom-kernel")

    <<~EOS
      oMLX is installed without the native custom kernels.
      GLM-5.2, MiniMax M3, Bonsai, Qwen3.5/3.6/4 and other models run on much slower
      generic paths and use more memory. To build the kernels (needs full Xcode with
      the Metal toolchain):
        brew reinstall jundot/omlx/omlx --with-custom-kernel
    EOS
  end

  def confirm_install_without_custom_kernel
    opoo <<~EOS
      Installing oMLX without the native custom kernels is not recommended.
      GLM-5.2, MiniMax M3, Bonsai, Qwen3.5/3.6/4 and other models fall back to much
      slower generic paths and use more memory (GLM-5.2 prefill is about 30x slower).
      Install with the kernels instead (needs full Xcode with the Metal toolchain):
        brew install jundot/omlx/omlx --with-custom-kernel
    EOS
    print "Install without the custom kernels and accept the slower speed? [y/N] (cancels in 30s) "
    $stdout.flush
    # Homebrew: builds run on a pseudo-terminal with no EOF, so an untimed read hangs unattended installs.
    answer = $stdin.gets if $stdin.wait_readable(30)
    puts if answer.nil?
    return if %w[y yes].include?(answer.to_s.strip.downcase)

    odie <<~EOS
      Installation cancelled. Install with the custom kernels:
        brew install jundot/omlx/omlx --with-custom-kernel
      To install without them from a script, answer the prompt on stdin:
        echo y | brew install jundot/omlx/omlx
    EOS
  end

  def verify_custom_kernels(python)
    system python, "-c", <<~PYTHON
      from omlx.custom_kernels import native_kernel_status
      status = native_kernel_status()
      failed = {name: report["import_error"] for name, report in status.items()
                if not report["available"]}
      assert status and not failed, failed
    PYTHON
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/omlx --version")
    system libexec/"bin/python", "-c",
           "import pathlib, omlx_web; " \
           "assert (pathlib.Path(omlx_web.__file__).parent / 'templates/dashboard.html').is_file()"
    system libexec/"bin/python", "-c",
           "import spacy; spacy.load('en_core_web_sm')"
    verify_custom_kernels(libexec/"bin/python") if build.with?("custom-kernel")
  end
end
