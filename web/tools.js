const field = ['field','Reading field','rect',null];
const coord = ['point','Read position','point',[85,300]];
const line = [
  ['first','Line start','point',[43,300]],
  ['last','Line end','point',[234,300]]
];
const bright = ['bright','First patch','rect',{x:56,y:281,w:54,h:42}];
const dark = ['dark','Second patch','rect',{x:142,y:281,w:50,h:42}];
const white = ['white','Neutral patch','rect',{x:498,y:284,w:28,h:28}];
const photo = ['photo','Photograph','photo'];
const photoB = ['photo_b','Second photograph','photo-b'];
const capture = ['photos','Capture photographs','photos'];
const artworks = ['views','Artwork views in slot order','references'];
const orientations = ['auto','vertical','horizontal'];
const lineSky = ['channel','Image channel','select','luma',['luma','linear','red','green','blue']];
const gain = ['minimum_coverage','Minimum coverage','number',.75];
const views = [['views','View count','number',3],['view','View number','number',1],
  ['aperture','Extraction aperture','select','center',['center','mean']],['reverse','Reverse order','bool',false]];
const genericPlan = [['slot_count','View count','number',3],['reverse','Reverse order','bool',false]];
const contrast = [
  ['threshold','Minimum signed contrast','number',.16],['max_gap','Maximum gap (°)','number',10],
  ['repeat_disagreement','Maximum repeat difference','number',.2],gain,['max_clip','Maximum clipping','number',.2]
];
const bleed = [
  ['intended','Intended artwork slot','number',1],['max_error','Maximum RGB residual','number',.16],
  ['min_separation','Minimum artwork separation','number',.04],['light_space','RGB space','select','srgb',['srgb','linear']]
];
const details = [
  ['direction','Edge direction','select','auto',orientations],['aperture_px','Edge range (px)','number',9],
  ['subpixels','Subpixels per bin','number',4]
];
const page = [
  ['paper','Paper size','select','a4',['a4','a3','letter','tabloid']],['landscape','Landscape','bool',false],
  ['margin','Printer margin (mm)','number',15]
];
const defects = [
  ['radius','Neighborhood radius','number',5],['threshold','Intensity difference','number',.09],
  ['minimum_pixels','Minimum region pixels','number',12],['polarity','Mark color','select','both',['both','light','dark']]
];
const colors = [
  ['threshold','Color distance limit','number',8],['chroma_only','Ignore brightness','bool',false],white
];
const black = ['black','Black control images','blacks'];
const flat = ['flat','Flat control images','flats'];
const capStatus = [
  ['shadow_floor','Shadow clipping limit','number',.02],['highlight_ceiling','Highlight channel limit','number',.98],
  ['detail_threshold','Gradient limit','number',.04],gain
];
const playback = [
  ['tile_width','Tile width (px)','number',220],['columns','Columns','number',3],
  ['sheet_bg','Background','select','paper',['paper','charcoal']],['show_grid','Overlay grid','bool',false]
];
const datasets = [
  ['plane','Reference original','plane'],
  ['plane_points','Reference marks','points',[[18,18],[581,18],[18,362],[581,362]]],
  ['photo_points','Matching photograph marks','points',[[17,17],[580,17],[17,361],[580,361]]]
];
const fineTextTargets = ['targets','Circled fine-text blocks (one per line: x, y, w, h, angle # label)','targets',
  '44, 56, 192, 17, -15 # AngleProof title\n45, 266, 108, 28, 0 # Verdigris\n255, 272, 42, 17, 8 # V02 mark\n352, 158, 120, 22, 0 # Angle target'];
const bracketLimits = [
  ['max_pair_span_deg','Max ° between the two bracketing photos','number',12],
  ['minimum_text_pixels','Min countable original pixels / frame','number',300]
];
const bracketAdvanced = [
  ['minimum_frame_coverage','Minimum framed fraction (half frame fails)','number',.9],
  ['white_level','Blown-white level (0.5–1)','number',.98]
];
const savedPlan = ['plan_reading','Reshoot plan to re-check · 选择补拍计划复查','plan'];
const blankTargets = ['targets','Fine-text blocks (optional if a plan is chosen): x, y, w, h, angle # label','targets',''];

export const groups = [
  ['Original and placement',{
    'pixel':['Original pixel','Read the stored pixel at an original coordinate.',false,[coord]],
    'crop':['Evidence crop','Save a native PNG or adopt the selected field.',false,[field]],
    'ruler':['Physical ruler','Mark a known dimension to establish printable scale.',false,line,[['millimeters','Known length (mm)','number',25]]],
    'ruler-spans':['Check several ruler spans','Compare several native ruler spans and adopt their consistent scale.',false,
      [['spans','Start x, y, end x, y, length (mm) per span','spans',[[51,260,163.5,260,25],[53,345,143,345,20]]]],
      [['maximum_percent_error','Maximum scale error (%)','number',2],['minimum_original_support','Minimum original support','number',.9]]],
    'placement':['Place original','Pair shift, affine or perspective markers with the flat reference.',true,
      [['photo','Original to place','any-original'],['method','Model','select','shift',['shift','affine','perspective']],...datasets,field]],
    'registered-pixel':['Registered pixel probe','Read source coordinates and original values in the placed photo.',true,[photo,coord]],
    'coverage':['Aligned footprint','See which parts of the reference appear in the selected photos.',true,[field,capture]],
    'displacement':['Compare placements','Read the original coordinates at a grid of matched points.',true,
      [field,photo,photoB],[['grid','Grid division','number',5]]]
  }],
  ['View conditions',{
    'view-zones':['Readable angle bands','Find supported view boundaries using two contrasting patches.',true,
      [bright,dark,capture],contrast],
    'band-probe':['Adopted band probe','Re-open the closest observed photograph in an adopted view band.',true,
      [coord,['angle','Viewing angle (°)','number',-12],capture]],
    'repeatability':['Capture repeatability','Compare multiple exposures at the same camera angle.',true,
      [bright,dark,capture],[['threshold','Maximum contrast span','number',.15]]],
    'angle-pixels':['Angular point series','Read one mapped location across the captured angles.',true,[coord,capture],[['half_width','Neighborhood half-width','number',3]]],
    'motion-amplitude':['Brightness swing','Look for regions whose brightness changes as the camera moves.',true,[field,capture],
      [['threshold','Brightness threshold','number',.24],['needed_captures','Minimum samples','number',3]]],
    'rail':['Viewing station scale','Translate capture angles to a carriage or curved rail.',true,[capture],
      [['station_axis','Rail shape','select','carriage',['carriage','radius']],['distance_mm','Viewing distance (mm)','number',500],
       ['pivot_mm','Zero position (mm)','number',0],['zero_angle_deg','Zero correction (°)','number',0],
       ['first_station','First rail point','number',-130],['last_station','Last rail point','number',130],['positions','Marks','number',9]]]
  }],
  ['Ribs and print',{
    'pitch':['Lens pitch and slant','Fit the frequency, offset and slant from a scan.',false,[field],
      [['pitch_min','Smallest pitch (px)','number',6],['pitch_max','Largest pitch (px)','number',16],['maximum_slope','Maximum slant (px/row)','number',.32]],'scan'],
    'phase-strip':['Rib phase profile','Compare luminance and frequency across the adopted rib period.',false,
      [field],[['bins','Phase bins','number',32]],'scan'],
    'pitch-check':['Rib ruler backcheck','Count rib spacings and check the expected physical frequency.',false,
      [['first','First imaged ridge','point',[51,170]],['last','Last imaged ridge','point',[168,170]]],
      [['cycles','Spaces between ridges','number',10]],'scan'],
    'slot':['View-slot probe','Read the current view lane for one scan pixel.',false,[field,coord],genericPlan,'scan'],
    'extract':['Extract a view','Read one slot per physical rib from the inspection scan.',false,[field,...views],[], 'scan'],
    'extraction-probe':['Extracted pixel source','Inspect the scan coordinates that supply one extracted pixel.',false,
      [field,...views,['output_point','Extracted x / row','pair',[15,130]]],[],'scan'],
    'interlace':['Interlace artwork','Build a proof using artworks assigned to individual view slots.',true,
      [field,artworks],genericPlan],
    'trim-probe':['Physical trim probe','Read millimeters to each cut edge of a native crop.',false,[field,coord]],
    'press':['Actual-size proof','Export a PDF with a control ruler and crop marks.',false,[field],page],
    'staircase':['Pitch ladder','Print multiple frequencies with a shared phase at the center mark.',true,[field,artworks],
      [...genericPlan,...page,['trial_count','Trial strips','number',5],['trial_step_lpi','Pitch step (LPI)','number',.3]]],
    'cut-edge':['Cut line drift','Follow a visible edge and measure how far it moves from a marked cut.',false,
      [['first','Start along cut','point',[448,42]],['last','End along cut','point',[448,118]]],
      [['half_width','Search each side (px)','number',12],['threshold','Minimum gradient','number',.065],['prominence','Peak prominence','number',.035]]]
  }],
  ['Appearance and capture',{
    'bleed':['View bleed','Estimate unintended artwork in one photo using registered reference images.',true,
      [field,photo,artworks],bleed],
    'bleed-sweep':['View bleed by angle','Measure artwork mixing at every selected capture.',true,[field,capture,artworks],bleed],
    'difference':['Aligned difference','Compare signed brightness between two placed captures.',true,[field,photo,photoB],
      [['gain','Display gain','number',1],['threshold','Absolute difference','number',.14]]],
    'gray-chart':['Gray chart','Measure nominal gray levels and make a tone-reference image.',true,
      [['chart','Gray chart field','rect',{x:307,y:278,w:235,h:43}],field,photo],
      [['direction','Chart direction','select','across',['across','down']],['levels','Nominal gray levels','values',[.13,.29,.46,.65,.83]]]],
    'highlight':['Highlight candidates','Mark bright low-chroma regions and compare with a neutral control.',true,
      [field,white,photo],[['minimum_luma','Minimum brightness','number',.85],['maximum_chroma','Maximum chroma','number',.1],
       ['minimum_pixels','Minimum area','number',15]]],
    'neutral':['Neutral color drift','Track RGB drift on a neutral patch across the captured angles.',true,[white,capture],[gain]],
    'capture-check':['Capture check','Inspect clipped shadows, clipped channels and edge detail.',true,[field,photo],capStatus],
    'capture-sweep':['Capture quality sweep · 拍摄质量扫查','Flag selected originals for visible acquisition defects and re-check a fine-text bracket plan.',true,
      [field,savedPlan,blankTargets,capture],capStatus],
    'flat-check':['Camera flat support','Find where black and flat controls support a correction.',true,[field,black,flat]],
    'flat-correct':['Camera correction','Render a separate flat-corrected capture using black and flat controls.',true,
      [field,photo,black,flat],[['mask_clipped','Hide corrected pixels outside range','bool',false]]],
    'flat-pixel':['Camera correction probe','Check the black, flat and observed values at a matched coordinate.',true,
      [coord,photo,black,flat]],
    'color-shift':['View color shift','Compare the visible Lab shift between two aligned captures.',true,[field,photo,photoB],colors],
    'color-sweep':['Color shift by angle','Track relative color change from a fixed reference photograph.',true,[field,photo,capture],colors],
    'edge-target':['Edge target transfer','Estimate image-space detail from a visible chart edge.',true,
      [['field','Edge rectangle','rect',{x:343,y:42,w:220,h:76}],photo],details],
    'bars':['Printed bar contrast','Measure one repeated bar target at a captured angle.',true,
      [['field','Bar target field','rect',{x:350,y:178,w:206,h:35}],photo],
      [['bars_orientation','Bars run','select','vertical',['vertical','horizontal']],['bar_period','Pair spacing (px)','number',22]]],
    'bars-sweep':['Bar target by angle','Measure the printed bar contrast in each captured photograph.',true,
      [['field','Bar target field','rect',{x:350,y:178,w:206,h:35}],capture],
      [['bars_orientation','Bars run','select','vertical',['vertical','horizontal']],['bar_period','Pair spacing (px)','number',22]]],
    'detail-sweep':['Detail by angle','Compare edge target response in the selected captures.',true,
      [['field','Edge rectangle','rect',{x:343,y:42,w:220,h:76}],capture],details],
    'defects':['Local marks','Look for high or low pixels against a supported neighborhood.',false,[field],defects],
    'defect-persistence':['Recurring marks','Track whether local marks recur around the same image location.',true,[field,capture],
      [...defects,['needed_captures','Minimum samples','number',3],['vote_fraction','Minimum vote fraction','number',.7]]]
  }],
  ['Fine-text reshoot · 补拍旁证',{
    'reshoot-plan':['Fine-text reshoot order · 补拍顺序','Circle fine words on the reference and set each corroboration angle. Plan a minimum-movement shooting order across the rig stops; unshot stops are only expected, never counted as captured.',true,
      [fineTextTargets,
       ['stops','Rig stop angles (°, comma separated)','values',[-24,-18,-12,-6,0,6,12,18,24]],
       ['current_angle','Rig current angle (°)','number',0],
       ['shot_limit','New shots allowed this trip','number',4],
       ['minimum_complete','Minimum blocks to clear — then minimize travel (optional)','number',null],
       ...bracketLimits,capture],
      bracketAdvanced],
    'reshoot-check':['Bracket re-check · 待补复查','Re-measure a saved plan or circled blocks against the real imported originals. A half-framed or blown-white side keeps a block 待补.',true,
      [savedPlan,blankTargets,...bracketLimits,capture],
      bracketAdvanced]
  }],
  ['Measured evidence',{
    'histogram':['Intensity histogram','Count pixels by intensity and inspect a median example.',false,[field],
      [lineSky,['bins','Histogram bins','number',24]]],
    'line':['Intensity profile','Measure along an original line, optionally averaged across its width.',false,line,
      [lineSky,['half_width','Half-width (px)','number',2]]],
    'strip':['Straighten a strip','Sample both sides of a tilted line into a rectangular evidence image.',false,line,
      [['half_width','Half-width (px)','number',10]]],
    'uniformity':['Patch uniformity','Compare supported brightness across an image grid.',false,[field],[['grid','Grid size','number',5],gain]],
    'density':['Relative optical density','Measure from a known white region on the original.',false,[field,white],[lineSky]],
    'contact':['Angular contact sheet','Print a grid of aligned views for easy inspection.',true,[field,capture],playback],
    'blink':['Angle blink proof','Compare aligned views in an animated PNG.',true,[field,capture],
      [['duration_ms','Nominal frame duration','number',400],['blends','Dissolve frames','number',0],
       ['respect_angles','Time by angular gap','bool',true],['backward','Reverse sequence','bool',false]]],
    'saved-compare':['Compare saved readings','Review differences between two readings from the same tool.',false,
      [['earlier','First saved reading','reading'],['later','Second saved reading','reading-b']]]
  }]
];

export const tools = Object.fromEntries(groups.flatMap(([unused,toolset]) => Object.entries(toolset)));
export const roleName = {target:'Reference plane',scan:'Inspection scans',photo:'Angle photographs',
  reference:'Artwork views',black:'Black controls',flat:'Flat controls',glare:'Other controls'};
