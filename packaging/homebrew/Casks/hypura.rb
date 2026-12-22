cask "hypura" do
  version "0.3.8"
  sha256 "e708e9c0778b37eac4cb52fcfc5a4a1ebb3388ea353f5615bbd39b734a2acb91"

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
