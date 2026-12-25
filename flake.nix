{
  inputs = {
    self.submodules = true;
    nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    zig-overlay = {
      url = "github:mitchellh/zig-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
      zig-overlay,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
          overlays = [ zig-overlay.overlays.default ];
        };
        zig = pkgs.zigpkgs."0.14.1";
        ffmpegDeps = pkgs.lib.optionals pkgs.stdenv.isLinux [ pkgs.libva ];
        deps = pkgs.runCommand "glyph-zig-deps" {
          nativeBuildInputs = [ zig pkgs.cacert ];
          outputHashMode = "recursive";
          outputHash = "sha256-ZW8qBm+KU57kdZ0flAO0bzM7hvB+Ul1bvvSYrspzVbQ=";
        } ''
          export ZIG_GLOBAL_CACHE_DIR="$TMPDIR/zig"
          export ZIG_LOCAL_CACHE_DIR="$TMPDIR/local"
          cd ${self}
          zig build --fetch
          cp -r "$ZIG_GLOBAL_CACHE_DIR/p" "$out"
        '';

        glyph = pkgs.stdenv.mkDerivation {
          pname = "glyph";
          version = builtins.head (builtins.match ''.*[.]version = "([^"]+)",.*'' (builtins.readFile ./build.zig.zon));
          src = self;

          nativeBuildInputs = [
            zig
            pkgs.pkg-config
            pkgs.makeWrapper
          ];

          buildInputs = ffmpegDeps;

          buildPhase = ''
            export ZIG_GLOBAL_CACHE_DIR="$TMPDIR/zig"
            zig build -j"$NIX_BUILD_CORES" -Doptimize=ReleaseFast --system ${deps} \
              ${pkgs.lib.optionalString pkgs.stdenv.isLinux "--search-prefix ${pkgs.libva.dev} --search-prefix ${pkgs.libva.out}"}
          '';

          installPhase = ''
            mkdir -p $out/bin
            cp zig-out/bin/glyph $out/bin/

          '' + pkgs.lib.optionalString pkgs.stdenv.isLinux ''
            patchelf --set-interpreter "${pkgs.stdenv.cc.bintools.dynamicLinker}" $out/bin/glyph
            wrapProgram $out/bin/glyph --prefix LD_LIBRARY_PATH : "${pkgs.lib.makeLibraryPath ffmpegDeps}"
          '';
        };
      in
      {
        packages.default = glyph;

        devShells.default = pkgs.mkShell {
          inputsFrom = [ glyph ];
          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath ffmpegDeps;
          C_INCLUDE_PATH = pkgs.lib.optionalString pkgs.stdenv.isLinux "${pkgs.libva.dev}/include";
        };
      }
    );
}
