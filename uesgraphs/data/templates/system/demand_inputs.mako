  Modelica.Blocks.Sources.CombiTimeTable ${name_demand + 'Table'}(
    tableOnFile=true,
    tableName="demand",
    columns={2},
    fileName=Modelica.Utilities.Files.loadResource(
      "modelica://${name_model}/Resources/Inputs/demand_${name_demand}_heat.txt"
    ),
## LinearSegments statt ContinuousDerivative: Akima/kubisch ueberschwingt an steilen
## Lastflanken zwischen nicht-negativen 15-min-Stuetzstellen UNTER 0 -> Q_flow_input
## wird transient negativ und bricht das Substation-Modell (teilt durch cp*dT). Linear
## bleibt im Wertebereich der Stuetzstellen, also bei >=0-Demand nie negativ.
    smoothness=Modelica.Blocks.Types.Smoothness.LinearSegments,
    extrapolation=Modelica.Blocks.Types.Extrapolation.Periodic)
    annotation(Placement(transformation(
      extent={{-2,-2},{2,2}},
      rotation=0,
      origin={-70, ${str(round(80 - i*160/(max(number_of_demands-1.0, 1.0)), 4))}}
    )));

