"""Field order for extraction, evidence selection and presentation."""
ORDER = {
    "construction_site": "camera_angle shot_scale main_subject foreground center structure_detail background_site",
    "building_photo": "camera_angle main_subject surroundings landscape design_features shot_scale",
    "architectural_render": "viewpoint main_subject surroundings landscape design_features space_type",
    "technical_drawing": "drawing_type components representation main_subject has_dimensions has_annotations has_title_block",
    "cad_bim_model": "view_type components systems display_mode highlighted_elements color_coding main_subject",
    "chart_diagram": "chart_type structure relationships nodes main_subject",
    "defect_inspection": "affected_component visible_signs defect_pattern visible_extent has_measurement_tool has_marking camera_angle",
    "document": "document_type layout_type writing_type has_table has_handwriting has_stamp has_signature page_visibility main_subject",
    "equipment": "equipment_type visible_activity location_context attachments camera_angle color main_subject",
    "logo_branding": "symbol_description dominant_colors background logo_type orientation shape main_subject",
    "map_location": "map_type markers surroundings roads boundaries terrain main_subject",
    "material": "material_type material_form surface_texture storage_condition packaging color camera_angle main_subject",
    "people_event": "activity environment objects clothing camera_angle main_subject",
    "screenshot": "interface_type visible_content alerts windows main_subject",
    "other": "main_subject environment visual_attributes objects activity dominant_colors",
}
ORDER = {cat: tuple(keys.split()) for cat, keys in ORDER.items()}


def priority_fields(category):
    # Leave at least one slot for similarity ranking in non-site captions.
    if category == "construction_site":
        return ("camera_angle", "shot_scale", "main_subject")
    if category in ("building_photo", "architectural_render"):
        return ORDER[category][:4]
    return ORDER.get(category, ())[:3]

