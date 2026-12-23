{
  description = "Nix Julia Shell";

  inputs.nixpkgs.url = "https://channels.nixos.org/nixos-unstable/nixexprs.tar.zst";

  outputs = inputs@{ self, nixpkgs, ... }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
    in
    {
      devShells = forAllSystems (system:
        let pkgs = import nixpkgs { inherit system; };
        in {
          default = pkgs.mkShellNoCC {
            packages = [ pkgs.julia ];
            shellHook = ''
              alias julia-me='julia --startup-file=yes --handle-signals=yes --sysimage-native-code=yes --compiled-modules=yes --pkgimages=yes --banner=yes --color=yes --history-file=yes --depwarn=yes --warn-overwrite=yes --warn-scope=yes --optimize=3 --min-optlevel=3 --debug-info=2 --inline=yes --check-bounds=yes --math-mode=ieee --polly=yes --compile=all --permalloc-pkgimg=yes --output-incremental=no --task-metrics=no --trim=no --code-coverage=none --track-allocation=none --heap-size-hint=10% --project --'
              alias julia-me-fast='julia --startup-file=yes --handle-signals=yes --sysimage-native-code=yes --compiled-modules=yes --pkgimages=yes --banner=yes --color=yes --history-file=yes --depwarn=yes --warn-overwrite=yes --warn-scope=yes --optimize=3 --min-optlevel=3 --debug-info=0 --inline=yes --check-bounds=no --math-mode=fast --polly=yes --compile=all --permalloc-pkgimg=yes --output-incremental=no --task-metrics=no --trim=no --code-coverage=none --track-allocation=none --threads 12,1 --gcthreads 12,1 --heap-size-hint=70% --project --'

              julia --version
              echo "Julia is ready!"
            '';
          };
        }
      );
    };
}
