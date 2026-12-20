# Publishing the Hypura Homebrew Cask Tap

To let any macOS Apple Silicon user install Hypura in one command:

```sh
brew tap lschaffer/tap
brew trust lschaffer/tap
brew install --cask lschaffer/tap/hypura
```

## One-Time Setup (2 minutes)
1. Create a public GitHub repository named **`lschaffer/homebrew-tap`**.
2. Copy `packaging/homebrew/Casks/hypura.rb` into `Casks/hypura.rb` in that repo and push to `main`:
   ```sh
   git clone https://github.com/lschaffer/homebrew-tap.git
   mkdir -p homebrew-tap/Casks
   cp packaging/homebrew/Casks/hypura.rb homebrew-tap/Casks/hypura.rb
   cd homebrew-tap
   git add Casks/hypura.rb
   git commit -m "feat: add hypura cask"
   git push origin main
   ```
3. Verify locally (using native Apple Silicon `/opt/homebrew/bin/brew`):
   ```sh
   brew tap lschaffer/tap
   brew trust lschaffer/tap
   brew info --cask lschaffer/tap/hypura
   brew install --cask lschaffer/tap/hypura
   ```

## Updating for Future Releases
Update `version` and `sha256` (`shasum -a 256 dist/Hypura-vX.Y.Z-macOS-arm64.dmg`) in `Casks/hypura.rb` after publishing the GitHub Release asset.
