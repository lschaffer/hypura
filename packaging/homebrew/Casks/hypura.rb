cask "hypura" do
  version "0.3.6"
  sha256 "5dbc35682c66605049480bff3490bf74651ccc7d6ee475eebf153e438266c81d"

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
