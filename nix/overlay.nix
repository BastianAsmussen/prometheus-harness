{ inputs, ... }:
let
  mkBuild = import ./_build.nix { inherit inputs; };
in
{
  flake.overlays.default = final: _prev: {
    prometheus-eval = (mkBuild final).binary;
  };
}
