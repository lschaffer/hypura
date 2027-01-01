cask "hypura" do
  version "0.3.9"
  sha256 "a5f2b4e6c24742b7d23690093cde74ae7fb44a6efeb9d5dcff99789f1485bbdd"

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
