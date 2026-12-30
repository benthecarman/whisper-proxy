{
  lib,
  aws-lc,
  pkg-config,
  rustPlatform,
}:

rustPlatform.buildRustPackage {
  pname = "whisper-proxy";
  version = "0.1.0";

  src = lib.fileset.toSource {
    root = ./.;
    fileset = lib.fileset.unions [
      ./Cargo.toml
      ./Cargo.lock
      ./src
    ];
  };

  nativeBuildInputs = [ pkg-config ];
  buildInputs = [ aws-lc ];
  cargoLock.lockFile = ./Cargo.lock;

  meta = {
    description = "OpenAI-compatible speech-to-text router (Mistral Voxtral + xAI Grok)";
    homepage = "https://github.com/benthecarman/whisper-proxy";
    license = lib.licenses.mit;
    mainProgram = "whisper-proxy";
  };
}
