{
  description = "Prometheus Anthropic: evaluation and autonomy benchmarking for tool-using agents.";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    import-tree.url = "github:vic/import-tree";

    flake-parts = {
      url = "github:hercules-ci/flake-parts";
      inputs.nixpkgs-lib.follows = "nixpkgs";
    };

    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    charon = {
      url = "github:AeneasVerif/charon";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    aeneas = {
      url = "github:AeneasVerif/aeneas/b89ab1eb38812ae8d668fae9974bbb92ca3eb37f";
      inputs.charon.follows = "charon";
    };
  };

  outputs = inputs: inputs.flake-parts.lib.mkFlake { inherit inputs; } (inputs.import-tree ./nix);
}
