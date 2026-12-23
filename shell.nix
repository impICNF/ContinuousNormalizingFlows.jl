let
  # nixpkgs = fetchTarball "https://channels.nixos.org/nixos-unstable/nixexprs.tar.zst";
  # pkgs = import nixpkgs { };
  pkgs = import <nixpkgs> { };
in
pkgs.mkShellNoCC {
  packages = [ pkgs.julia ];
  shellHook = ''
    julia --version
    echo "Julia is ready!"
  '';
}
