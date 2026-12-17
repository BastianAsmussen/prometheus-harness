# The evaluation binary for any package set.
{ inputs }:
pkgs:
let
  inherit (pkgs) lib;
  root = ../.;
  atRoot = map (lib.path.append root);

  # Non-Rust files the build or tests read.
  crates = lib.fileset.fileFilter (
    file:
    builtins.any file.hasExt [
      "md"
      "toml"
      "txt"
      "json"
      "rs"
      "sse"
    ]
  ) (root + "/crates");

  src = lib.fileset.toSource {
    inherit root;
    fileset = lib.fileset.unions (
      (atRoot [
        "Cargo.toml"
        "Cargo.lock"
        "clippy.toml"
        "analysis"
        "evals"
        "scripts"
      ])
      ++ (map lib.fileset.maybeMissing (atRoot [
        "rust-toolchain.toml"
        "verification"
      ]))
      ++ [ crates ]
    );
  };

  version = (lib.importTOML (root + "/Cargo.toml")).workspace.package.version;

  cargoLock = {
    lockFile = root + "/Cargo.lock";
  };

  bundledSys = "unset AWS_LC_SYS_USE_SYSTEM LIBSQLITE3_SYS_USE_PKG_CONFIG ZSTD_SYS_USE_PKG_CONFIG LIBGIT2_NO_VENDOR LIBSSH2_SYS_USE_PKG_CONFIG LIBZ_SYS_STATIC";

  crate =
    rustPlatform: args:
    rustPlatform.buildRustPackage (
      {
        inherit version src cargoLock;
        strictDeps = true;
        doCheck = false;
        preBuild = bundledSys;
      }
      // args
    );

  binary = crate pkgs.rustPlatform {
    pname = "prometheus-eval";
    cargoBuildFlags = [
      "-p"
      "prometheus-eval-cli"
    ];
    meta = {
      description = "Standalone evaluation and autonomy benchmarking harness for tool-using agents";
      homepage = "https://github.com/prometheus-harness/prometheus";
      license = lib.licenses.mit;
      mainProgram = "prometheus-eval";
      platforms = lib.platforms.linux ++ lib.platforms.darwin;
    };
  };
in
{
  inherit binary crate src version cargoLock bundledSys;
}
