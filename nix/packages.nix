{ inputs, ... }:
let
  mkBuild = import ./_build.nix { inherit inputs; };
in
{
  perSystem =
    { pkgs, system, ... }:
    let
      inherit (mkBuild pkgs) binary;
    in
    {
      packages = {
        default = binary;
        prometheus-eval = binary;
        charon = inputs.charon.packages.${system}.charon;
        aeneas = inputs.aeneas.packages.${system}.aeneas;
      };

      formatter = pkgs.nixfmt-tree;
    };
}
