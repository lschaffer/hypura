cask "hypura" do
  version "0.3.7"
  sha256 "cfc99265734b578c383b1fa80efd5c77dc378734f891de93d0c372dd1478ed16"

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
