import pandas as pd

# File paths
csv_path_small = '/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/spctr_stenden_auto_annotations/small_specimen/1/tracking_points.csv'
output_xml_path_small = '/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/spctr_stenden_auto_annotations/small_specimen/1/tracking_points_csv_to_xml.xml'

csv_path_large = '/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/spctr_stenden_auto_annotations/large_round_specimen/1/tracking_points.csv'
output_xml_path_large = '/media/public_data/datasets/internal/image/tracking/FixPoint/unannotated_data/spctr_stenden_auto_annotations/large_round_specimen/1/tracking_points_csv_to_xml.xml'


def extract_test_set_xml(input_path, output_path, start_frame):
    # Calculates the exact end frame to ensure a 1000-frame window
    end_frame = start_frame + 999

    try:
        df = pd.read_csv(input_path)
    except FileNotFoundError:
        print(f"Error: Could not find {input_path}")
        return

    # Isolate exactly the 1000 frames you want to evaluate
    df = df[(df['frame'] >= start_frame) & (df['frame'] <= end_frame)]
    df = df.sort_values(by='frame')

    if df.empty:
        print(f"Warning: No data found in CSV between frames {start_frame} and {end_frame}.")
        return

    track_data = df.set_index('frame')[['x', 'y', 'visibility']].to_dict('index')

    # CVAT XML structure
    xml_lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<annotations>',
        '  <version>1.1</version>',
        '  <track id="0" label="probe_tip" source="manual">'
    ]

    last_x, last_y = 0.0, 0.0

    # Iterate strictly within the 1000-frame window
    for frame in range(start_frame, end_frame + 1):
        if frame in track_data:
            data = track_data[frame]
            x = float(data['x']) if pd.notnull(data['x']) else last_x
            y = float(data['y']) if pd.notnull(data['y']) else last_y
            vis = data['visibility']

            is_outside = "1" if vis == 1 else "0"
            last_x, last_y = x, y

            xml_lines.append(
                f'    <points frame="{frame}" outside="{is_outside}" occluded="0" keyframe="1" points="{x:.2f},{y:.2f}" z_order="0"></points>'
            )
        else:
            xml_lines.append(
                f'    <points frame="{frame}" outside="1" occluded="1" keyframe="1" points="{last_x:.2f},{last_y:.2f}" z_order="0"></points>'
            )

    xml_lines.extend(['  </track>', '</annotations>'])

    with open(output_path, 'w') as f:
        f.write('\n'.join(xml_lines))

    print(f"Success! Extracted frames {start_frame} to {end_frame}. Saved to {output_path}")


if __name__ == "__main__":
    print("Processing small specimen Test Set...")
    extract_test_set_xml(csv_path_small, output_xml_path_small, start_frame=413)

    print("\nProcessing large specimen Test Set...")
    extract_test_set_xml(csv_path_large, output_xml_path_large, start_frame=980)