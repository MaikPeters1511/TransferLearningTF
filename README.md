# Image Classification via Transfer Learning mit ML.NET & TensorFlow

Dieses Projekt zeigt, wie man mithilfe von **ML.NET** und einem vortrainierten **TensorFlow Inception-v3-Modell** einen eigenen Bildklassifikator trainiert. Durch **Transfer Learning** nutzen wir die bereits gelernten visuellen Features des Inception-Modells und trainieren lediglich eine neue Klassifizierungsschicht am Ende für unsere spezifischen Klassen (`food`, `toy`, `appliance`).

---

## 🛠️ Projektstruktur

Das Projekt ist wie folgt aufgebaut:

*   **[Program.cs](file:///Users/maiki/Desktop/projekte/TransferLearningTF/TransferLearningTF/Program.cs)**: Der Einstiegspunkt des Programms. Definiert die ML.NET-Pipeline, lädt das TensorFlow-Modell, trainiert den Klassifikator (`LbfgsMaximumEntropy`), evaluiert das Modell und führt Einzelbild-Vorhersagen durch.
*   **[ImageData.cs](file:///Users/maiki/Desktop/projekte/TransferLearningTF/TransferLearningTF/ImageData.cs)**: Datenmodell für die Eingabedaten (Bildpfad und zugehöriges Label).
*   **[ImagePrediction.cs](file:///Users/maiki/Desktop/projekte/TransferLearningTF/TransferLearningTF/ImagePrediction.cs)**: Datenmodell für die Vorhersageergebnisse (Vorhersagelabel und Konfidenz-Scores).
*   **[TransferLearningTF.csproj](file:///Users/maiki/Desktop/projekte/TransferLearningTF/TransferLearningTF/TransferLearningTF.csproj)**: Projektdatei mit NuGet-Paketen (`Microsoft.ML`, `Microsoft.ML.ImageAnalytics`, `Microsoft.ML.TensorFlow`) und Build-Targets für macOS Native-Bibliotheken.

---

## 📋 Voraussetzungen

1.  **.NET 8.0 SDK** (oder neuer)
2.  **macOS-spezifisch (Apple Silicon / Intel)**:
    Für die Ausführung von TensorFlow unter macOS wird die native C-Bibliothek benötigt. Diese kann über Homebrew installiert werden:
    ```bash
    brew install libtensorflow
    ```
    Die Projektdatei ist so konfiguriert, dass sie die native `libtensorflow.dylib` automatisch aus dem Homebrew-Verzeichnis in das Build-Ausgabeverzeichnis kopiert.

---

## 🚀 Setup & Ausführung

### 1. Inception-Modell herunterladen
Das vortrainierte TensorFlow Inception-Modell ist nicht im Repository enthalten und muss heruntergeladen werden:
*   Lade die Datei `tensorflow_inception_graph.pb` herunter (z.B. aus dem ML.NET-Tutorial).
*   Erstelle den Ordner `TransferLearningTF/assets/inception/` (falls noch nicht vorhanden).
*   Platziere die Datei `tensorflow_inception_graph.pb` in diesem Ordner.

### 2. Trainingsdaten vorbereiten
Die Bilder befinden sich im Ordner `TransferLearningTF/assets/images/`.
Die Zuordnung der Bilder zu Klassen erfolgt über TSV-Dateien:
*   **`tags.tsv`**: Für das Training (enthält Bilder von Brokkoli, Pizza, Teddybären und Toastern).
*   **`test-tags.tsv`**: Für die Evaluierung der Modellgenauigkeit.

### 3. Anwendung starten
Navigiere im Terminal in den Projektordner und führe den Befehl aus:
```bash
dotnet run --project TransferLearningTF
```

---

## 🧠 Funktionsweise von Transfer Learning

Die ML-Pipeline durchläuft folgende Schritte:

1.  **Bildtransformationen**:
    *   Bilder laden (`LoadImages`)
    *   Größenänderung auf $224 \times 224$ Pixel (`ResizeImages`)
    *   Extrahieren der Pixelwerte (`ExtractPixels`)
2.  **Featurisierung (TensorFlow)**:
    *   Das vortrainierte **Inception v3** Modell (`LoadTensorFlowModel`) wird geladen.
    *   Die Bilder werden durch das Modell geschoben. Am Layer `softmax2_pre_activation` greifen wir die extrahierten Features ab (ein hochdimensionaler Vektor, der die visuellen Eigenschaften des Bildes beschreibt).
3.  **Klassifikationsträger**:
    *   Die Labels werden in numerische Schlüssel umgewandelt (`MapValueToKey`).
    *   Ein neuer Klassifikator (**LbfgsMaximumEntropy** / Multiclass Logistic Regression) wird auf Basis der extrahierten TensorFlow-Features trainiert.
    *   Die vorhergesagten Schlüssel werden wieder in menschenlesbare Texte umgewandelt (`MapKeyToValue`).
