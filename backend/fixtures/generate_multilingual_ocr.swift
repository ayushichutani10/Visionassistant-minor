// Render reproducible local OCR fixtures using macOS Core Text shaping.
import CoreGraphics
import CoreText
import Foundation
import ImageIO
import UniformTypeIdentifiers

guard CommandLine.arguments.count == 2 else {
    fatalError("Pass an output directory for the generated PNGs.")
}
let destination = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: true)

func font(_ name: String) -> CTFont {
    let output = CTFontCreateWithName(name as CFString, 80, nil)
    precondition(CTFontCopyPostScriptName(output) as String == name, "Missing macOS font: \(name)")
    return output
}
let english = font("ArialMT")
let hindi = font("DevanagariSangamMN")
let tamil = font("TamilSangamMN")
let samples = [
    ("english", [("Welcome to the library", english), ("Please keep quiet", english)]),
    ("hindi", [("नमस्ते दुनिया", hindi), ("आपका स्वागत है", hindi)]),
    ("tamil", [("வணக்கம் உலகம்", tamil), ("தமிழ் மொழி", tamil)]),
    ("mixed", [("Welcome to the library", english), ("आपका स्वागत है", hindi), ("வணக்கம் உலகம்", tamil)]),
    ("tamil_expiry", [("காலாவதி தேதி", tamil), ("31 டிசம்பர் 2030", tamil)])
]

for (name, lines) in samples {
    let width = 1300
    let height = 95 + lines.count * 135
    let ctx = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                        space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
    ctx.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
    ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
    for (index, (text, typeface)) in lines.enumerated() {
        ctx.textPosition = CGPoint(x: 80, y: height - 130 - 135 * index)
        let attributes = [NSAttributedString.Key(kCTFontAttributeName as String): typeface]
        CTLineDraw(CTLineCreateWithAttributedString(NSAttributedString(string: text, attributes: attributes)), ctx)
    }
    let path = destination.appendingPathComponent("\(name).png")
    let encoder = CGImageDestinationCreateWithURL(path as CFURL, UTType.png.identifier as CFString, 1, nil)!
    CGImageDestinationAddImage(encoder, ctx.makeImage()!, nil)
    precondition(CGImageDestinationFinalize(encoder))
}
