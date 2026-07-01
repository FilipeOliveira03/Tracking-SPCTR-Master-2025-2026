import xml.etree.ElementTree as ET
import pandas as pd

# File paths for the small specimen
xml_path_small = '/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/spctr_stenden_auto_annotations/small_specimen/1/ground_truth.xml'
csv_path_small = '/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/spctr_stenden_auto_annotations/small_specimen/1/ground_truth_validated.csv'

# File paths for the large specimen
xml_path_large = '/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/spctr_stenden_auto_annotations/large_round_specimen/1/ground_truth.xml'
csv_path_large = '/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/spctr_stenden_auto_annotations/large_round_specimen/1/ground_truth_validated.csv'


def cvat_images_xml_to_csv(xml_path, csv_path, start_frame):
    end_frame = start_frame + 999

    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as e:
        print(f"Error parsing XML file {xml_path}: {e}")
        return

    data_records = []

    for image_tag in root.findall('.//image'):
        frame = int(image_tag.get('id'))

        # Filtra os frames irrelevantes
        if not (start_frame <= frame <= end_frame):
            continue

        points_tag = image_tag.find('points')

        if points_tag is not None:
            points_str = points_tag.get('points')
            occluded = points_tag.get('occluded', '0')
            outside = points_tag.get('outside', '0')

            try:
                x_str, y_str = points_str.split(',')
                x = int(float(x_str))
                y = int(float(y_str))
            except ValueError:
                x, y = 0, 0

            if outside == "1" or occluded == "1":
                visibility = 1
            else:
                visibility = 2
        else:
            x, y = 0, 0
            visibility = 1

        data_records.append({
            'point_id': 0,
            'frame': frame,
            'x': x,
            'y': y,
            'visibility': visibility
        })

    df_output = pd.DataFrame(data_records)
    if not df_output.empty:
        df_output = df_output.sort_values(by='frame').reset_index(drop=True)
        df_output.to_csv(csv_path, index=False)
        print(f"Success! CSV extracted and saved to: {csv_path}")
        print(f"Total frames processed: {len(df_output)}\n")
    else:
        print(f"Warning: No records found in the XML file {xml_path}.\n")


if __name__ == "__main__":
    print("Processing small specimen ground truth...")
    cvat_images_xml_to_csv(xml_path_small, csv_path_small, start_frame=413)

    print("Processing large specimen ground truth...")
    cvat_images_xml_to_csv(xml_path_large, csv_path_large, start_frame=980)