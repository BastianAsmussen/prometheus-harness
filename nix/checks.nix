{ inputs, ... }:
let
  mkBuild = import ./_build.nix { inherit inputs; };
in
{
  perSystem =
    { config, system, ... }:
    let
      pkgs = import inputs.nixpkgs {
        inherit system;
        overlays = [ (import inputs.rust-overlay) ];
      };
      rust = pkgs.rust-bin.stable."1.100.0".minimal.override {
        extensions = [
          "rustfmt"
          "clippy"
        ];
      };
      rustPlatform = pkgs.makeRustPlatform {
        cargo = rust;
        rustc = rust;
      };
      inherit (mkBuild pkgs) crate;

      check =
        name: command: extra:
        crate rustPlatform (
          {
            pname = "prometheus-eval-${name}";
            buildPhase = ''
              runHook preBuild
              ${command}
              runHook postBuild
            '';
            installPhase = "mkdir -p $out";
            dontCargoInstall = true;
          }
          // extra
        );
    in
    {
      checks = {
        inherit (config.packages) default;

        clippy = check "clippy" "cargo clippy --workspace --all-targets --offline" { };

        fmt = check "fmt" "cargo fmt --all --check" { };

        tests = check "tests" "cargo test --workspace --all-targets --offline" {
          nativeBuildInputs = with pkgs; [
            cacert
            git
            poppler-utils
            python3
          ];
          postUnpack = ''
            export HOME="$(mktemp -d)"
          '';
        };
      };
    };
}
