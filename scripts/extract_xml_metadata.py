# SCRIPT 7
from pathlib import Path
import xml.etree.ElementTree as ET
import pandas as pd

XML_ROOT = Path("./LIDC-IDRI/LIDC-IDRI-xml/tcia-lidc-xml")

records = []

ct_count = 0
cxr_count = 0

for xml_file in XML_ROOT.rglob("*.xml"):

    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()

        # extract namespace dynamically
        namespace = root.tag.split("}")[0].strip("{")

        ns = {"ns": namespace}

        # detect CXR XMLs
        if root.find(".//ns:CXRreadingSession", ns) is not None:
            cxr_count += 1
            continue

        reading_sessions = root.findall(".//ns:readingSession", ns)

        if len(reading_sessions) == 0:
            continue

        ct_count += 1

        for session in reading_sessions:

            nodules = session.findall("ns:unblindedReadNodule", ns)

            for nodule in nodules:

                nodule_id_elem = nodule.find("ns:noduleID", ns)

                if nodule_id_elem is None:
                    continue

                nodule_id = nodule_id_elem.text

                malignancy = None

                characteristics = nodule.find(
                    "ns:characteristics",
                    ns
                )

                if characteristics is not None:

                    malignancy_elem = characteristics.find(
                        "ns:malignancy",
                        ns
                    )

                    if malignancy_elem is not None:
                        malignancy = malignancy_elem.text

                rois = nodule.findall("ns:roi", ns)

                for roi in rois:

                    z_elem = roi.find(
                        "ns:imageZposition",
                        ns
                    )

                    z_position = (
                        z_elem.text
                        if z_elem is not None
                        else None
                    )

                    edge_maps = roi.findall(
                        "ns:edgeMap",
                        ns
                    )

                    xs = []
                    ys = []

                    for edge in edge_maps:

                        x_elem = edge.find(
                            "ns:xCoord",
                            ns
                        )

                        y_elem = edge.find(
                            "ns:yCoord",
                            ns
                        )

                        if x_elem is not None and y_elem is not None:

                            xs.append(int(x_elem.text))
                            ys.append(int(y_elem.text))

                    if len(xs) == 0:
                        continue

                    records.append({
                        "xml_file": str(xml_file),
                        "nodule_id": nodule_id,
                        "malignancy": malignancy,
                        "z_position": z_position,
                        "x_min": min(xs),
                        "x_max": max(xs),
                        "y_min": min(ys),
                        "y_max": max(ys)
                    })

    except Exception as e:
        print(f"Error parsing {xml_file}: {e}")

df = pd.DataFrame(records)

output_path = "./metadata.csv"

df.to_csv(output_path, index=False)

print("\n===== SUMMARY =====")
print(f"Total CT XMLs processed: {ct_count}")
print(f"Total CXR XMLs skipped: {cxr_count}")
print(f"Total ROI records extracted: {len(df)}")

print(f"\nSaved metadata to {output_path}")

print("\nSample:")
print(df.head())