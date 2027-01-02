{
  lib,
  pkg-config,
  rustPlatform,
  sqlite,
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
  buildInputs = [ sqlite ];

  cargoLock = {
    lockFile = ./Cargo.lock;
    outputHashes = {
      "tinyasr-0.1.0" = "sha256-ncOUDjXF8KAEr+8hBkEPMTKRN824hAaMWd47lEelP+c=";
    };
  };

  meta = {
    description = "OpenAI-compatible speech-to-text router (hosted, local, and custom endpoints)";
    homepage = "https://github.com/benthecarman/whisper-proxy";
    license = lib.licenses.mit;
    mainProgram = "whisper-proxy";
  };
}
