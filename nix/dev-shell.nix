{ inputs, ... }:
let
  mkBuild = import ./_build.nix { inherit inputs; };
in
{
  perSystem =
    { system, ... }:
    let
      pkgs = import inputs.nixpkgs {
        inherit system;
        overlays = [ (import inputs.rust-overlay) ];
      };
      inherit (mkBuild pkgs) binary;
      rust = pkgs.rust-bin.stable."1.100.0".minimal.override {
        extensions = [
          "rustfmt"
          "clippy"
        ];
      };
      aeneasBackends = pkgs.runCommand "aeneas-lean-backend" { } ''
        mkdir -p $out
        cp -r ${inputs.aeneas}/backends/lean/. $out
      '';
      basePackages =
        with pkgs;
        [
          rust
          just
          python3
          git
          poppler-utils
          rust-analyzer
        ];
    in
    {
      devShells.default = pkgs.mkShell {
        inputsFrom = [ binary ];
        packages = basePackages ++ [
          inputs.charon.packages.${system}.charon
          inputs.aeneas.packages.${system}.aeneas
          pkgs.elan
          aeneasBackends
        ];

        AENEAS_BACKENDS = "${aeneasBackends}";
        AENEAS_SOURCE = "${inputs.aeneas}";

        shellHook = ''
          export ELAN_HOME="''${ELAN_HOME:-$PWD/verification/.elan}"
          export CARGO_HOME="''${CARGO_HOME:-$PWD/.cargo-home}"
        '';
      };

      devShells.ci = pkgs.mkShell {
        inputsFrom = [ binary ];
        packages = basePackages;
        shellHook = ''
          export CARGO_HOME="''${CARGO_HOME:-$PWD/.cargo-home}"
        '';
      };
    };
}
