import AppKit
import Foundation
import Vision

if CommandLine.arguments.count < 2 {
    exit(1)
}

let imageURL = URL(fileURLWithPath: CommandLine.arguments[1])
guard let image = NSImage(contentsOf: imageURL),
      let cgImage = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    exit(2)
}

let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = true
request.recognitionLanguages = ["zh-Hans", "en-US"]

let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
do {
    try handler.perform([request])
} catch {
    fputs("Vision OCR failed: \(error)\n", stderr)
    exit(3)
}

let observations = (request.results ?? []).sorted {
    if abs($0.boundingBox.minY - $1.boundingBox.minY) > 0.03 {
        return $0.boundingBox.minY > $1.boundingBox.minY
    }
    return $0.boundingBox.minX < $1.boundingBox.minX
}

for observation in observations {
    if let text = observation.topCandidates(1).first?.string {
        print(text)
    }
}
