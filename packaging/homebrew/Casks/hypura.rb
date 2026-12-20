cask "hypura" do
  version "0.3.5"
  sha256 "5428c5ead7432352cf48d1d0b1ad06c2b687e457e42503f2310dc2caccb36d47"

  url "https://github.com/lschaffer/hypura/releases/download/v#{version}/Hypura-v#{version}-macOS-arm64.dmg"
  name "Hypura"
  desc "Storage-tier-aware local LLM inference engine & menu bar app for Apple Silicon"
  homepage "https://github.com/lschaffer/hypura"

  depends_on macos: :ventura
  depends_on arch: :arm64

  app "Hypura.app"
  binary "#{appdir}/Hypura.app/Contents/MacOS/hypura-bin", target: "hypura"

  zap trash: [
    "~/Library/Preferences/com.hypura.app.plist",
    "~/.hypura",
    "/tmp/hypura.log",
  ]
end
