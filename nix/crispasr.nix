{
  lib,
  stdenv,
  fetchFromGitHub,
  cmake,
}:
stdenv.mkDerivation (finalAttrs: {
  pname = "crispasr";
  version = "0.8.58";

  src = fetchFromGitHub {
    owner = "CrispStrobe";
    repo = "CrispASR";
    tag = "v${finalAttrs.version}";
    fetchSubmodules = true;
    hash = "sha256-R4WRmB5n0TwAc4/AFAaocg3orllBNRYUYfODvMdxBts=";
  };

  nativeBuildInputs = [ cmake ];

  cmakeFlags = [
    (lib.cmakeBool "BUILD_SHARED_LIBS" false)
    (lib.cmakeBool "CRISPASR_BUILD_TESTS" false)
  ]
  # In a Nix build ggml turns every x86 extension off, which is ten times slower.
  ++ map (f: lib.cmakeBool "GGML_${f}" stdenv.hostPlatform.isx86_64) [
    "SSE42"
    "AVX"
    "AVX2"
    "BMI2"
    "FMA"
    "F16C"
  ];

  buildFlags = [ "crispasr-cli" ];

  installPhase = ''
    runHook preInstall
    install -Dm755 bin/crispasr $out/bin/crispasr
    runHook postInstall
  '';

  meta = {
    description = "ggml speech recognition runtime; runs Cohere Transcribe 2 on a CPU";
    homepage = "https://github.com/CrispStrobe/CrispASR";
    license = lib.licenses.mit;
    mainProgram = "crispasr";
  };
})
