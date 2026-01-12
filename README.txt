Sperm Analysis Tool (v3.21)
A Python-based GUI application designed for the semi-automated measurement and morphological analysis of sperm length in microscopy images. This tool combines automated skeletonization algorithms with manual correction features to handle complex entanglements and noise.
===========================================================================================
Requirements
To run this software, you need Python installed. Install the required dependencies using pip:
pip install opencv-python numpy matplotlib scikit-image scipy networkx pandas openpyxl
===========================================================================================
Key Features
1. Image Processing & Segmentation
ROI Selection: Focus analysis on a specific Region of Interest.
Adaptive Enhancement: Includes Gamma correction, CLAHE (Contrast Limited Adaptive Histogram Equalization), and sensitivity adjustments.
Noise Removal: Automated removal of small objects and specific "Red Mask" filtering for artifacts.
Skeletonization: Converts binary masks into 1-pixel wide skeletons for length measurement.
2. Manual Interaction & Correction
Draw Curves: Manually bridge gaps or draw missing tails using a point-and-click interface (supports Undo).
Eraser Tools:
Rectangle Erase: Drag to ignore large rectangular areas.
Brush Erase: Fine-tune the mask by painting over noise in the preview window.
Navigation: Pan and Zoom capabilities for precise inspection of high-resolution images.
3. Data Analysis & Export
Automated Calculation: Computes total length using Minimum Spanning Tree (MST) algorithms to connect skeletal fragments.
Excel Integration:
Auto-loads manual.xlsx for ground-truth comparison.
Calculates relative error (%) against manual measurements.
Saves new measurements directly to Excel files.
===========================================================================================
Controls
Mode Selection: Use the buttons on the top panel (ROI, Draw, Erase, Brush, Pan).
Zooming: Scroll the mouse wheel in the "Preview" window to zoom in/out.
Drawing: Click to place points; double-click to finish a curve.
Panning: In Pan mode, click and drag the preview window to move around.
Parameter Guide
Block Size: Adjusts the neighborhood size for adaptive thresholding.
Higher values: Better for general shape extraction but may miss fine details.
Lower values: Captures details but increases noise sensitivity.
Sensitivity: Controls the threshold offset (Constant 'C'). Increase this value to detect fainter sperm tails (may introduce more background noise).
Gap Tol (Tolerance): The maximum distance (in pixels) the algorithm will search to automatically bridge broken skeleton fragments.
Pruning: The minimum length for branches. Any skeleton branch shorter than this value will be removed as noise (spurs).
Max Hole: Automatically fills small enclosed holes inside the detected object (morphological closing).
Gamma: Applies non-linear brightness correction. Lower values darken the image; higher values brighten shadows.
Use CLAHE: Enables Contrast Limited Adaptive Histogram Equalization to enhance local contrast in low-visibility regions.
Remove Red: specific filter to ignore/mask out red-colored artifacts or markers in the source image.
===========================================================================================
Usage Guide
Load Image: Click Load Image to select a microscopy file.
Select ROI: Drag a box on the "Main View" to define the processing area.
Adjust Parameters: Use the sliders on the right (Block Size, Sensitivity, etc.) to optimize the green mask overlay.
Refine: Use the Eraser to remove noise or Draw to bridge gaps.
Calculate: Click Calculate to generate the skeleton and measure length.
Save: Click Save to Excel to export the results.