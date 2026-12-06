// Paste into https://code.earthengine.google.com and click Run, then start the task in the Tasks tab.
// Output: one row per district (1966 boundaries, matching ICRISAT) and month, cropland-weighted.
// The export is heavy: run it once per period (e.g. 1981-1993, 1994-2005, 2006-2017) by changing START/END,
// then pass all files to scripts/prepare_real_data.py --gee a.csv b.csv c.csv
var START = 1981, END = 1993;

// --- districts: merge post-1966 districts into their 1966 parents (ICRISAT reports on 1966 boundaries) ---
var PARENT = ee.Dictionary({
  'Anuppur': 'Shahdol', 'Umaria': 'Shahdol', 'Ashoknagar': 'Guna', 'Burhanpur': 'East Nimar',
  'Barwani': 'West Nimar', 'Dindori': 'Mandla', 'Harda': 'Hoshangabad', 'Neemuch': 'Mandsaur',
  'Sheopur': 'Morena', 'Katni': 'Jabalpur', 'Bhopal': 'Sehore', 'Singrauli': 'Sidhi',
  'Alirajpur': 'Jhabua', 'Agar Malwa': 'Shajapur'});
var gaul = ee.FeatureCollection('FAO/GAUL/2015/level2').filter(ee.Filter.eq('ADM1_NAME', 'Madhya Pradesh'))
  .map(function (f) {
    var n = f.get('ADM2_NAME');
    return f.set('parent', ee.Algorithms.If(PARENT.contains(n), PARENT.get(n), n));
  });
var districts = ee.FeatureCollection(gaul.aggregate_array('parent').distinct().map(function (n) {
  var geom = gaul.filter(ee.Filter.eq('parent', n)).geometry().dissolve(1000);
  return ee.Feature(geom, {district: n, lat: geom.centroid(1000).coordinates().get(1)});
}));

// --- cropland weight: MODIS land cover (croplands = 1, cropland/natural mosaic = 0.5), as a fraction at 5 km ---
var lc = ee.ImageCollection('MODIS/061/MCD12Q1').filterDate('2010-01-01', '2011-01-01').first().select('LC_Type1');
var cropFrac = lc.eq(12).add(lc.eq(14).multiply(0.5))
  .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024})
  .reproject({crs: 'EPSG:4326', scale: 5000}).max(0.01);  // tiny floor so no district is fully masked

// --- inputs ---
var chirps = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY').select('precipitation');           // 1981-
var eraD = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR');                                // 1950-
var eraM = ee.ImageCollection('ECMWF/ERA5_LAND/MONTHLY_AGGR');
var modis = ee.ImageCollection('MODIS/061/MOD13Q1').select('NDVI');                         // Feb 2000-
var EMPTY = ee.Image.constant(0).updateMask(0);

var base = ee.Date.fromYMD(START, 1, 1);
var table = ee.FeatureCollection(ee.List.sequence(0, (END - START + 1) * 12 - 1).map(function (i) {
  var s = base.advance(i, 'month'), e = s.advance(1, 'month');
  var rain = chirps.filterDate(s, e);
  var day = eraD.filterDate(s, e);
  var nd = modis.filterDate(s, e);
  var img = rain.sum().rename('precip_mm')
    .addBands(rain.map(function (d) { return d.gte(50); }).sum().rename('heavy_rain_days'))
    .addBands(rain.map(function (d) { return d.lt(1); }).sum().rename('dry_days'))
    .addBands(day.select('temperature_2m').mean().subtract(273.15).rename('tmean_c'))
    .addBands(day.select('temperature_2m_max').mean().subtract(273.15).rename('tmax_c'))
    .addBands(day.select('temperature_2m_min').mean().subtract(273.15).rename('tmin_c'))
    .addBands(day.map(function (d) { return d.select('temperature_2m_max').gte(273.15 + 34); }).sum().rename('hot_days'))
    .addBands(day.select('volumetric_soil_water_layer_1').mean().rename('soil_moisture'))
    .addBands(eraM.filterDate(s, e).first().select('potential_evaporation_sum').multiply(1000).abs().rename('pet_mm'))
    .addBands(ee.Image(ee.Algorithms.If(nd.size().gt(0), nd.mean().multiply(0.0001), EMPTY)).rename('ndvi'))
    .updateMask(cropFrac);  // fractional mask = cropland-weighted mean
  var date = s.format('YYYY-MM-dd');
  return img.reduceRegions({collection: districts, reducer: ee.Reducer.mean(), scale: 5000, tileScale: 8})
    .map(function (f) { return f.set('date', date); });
})).flatten();

Export.table.toDrive({collection: table, description: 'district_monthly_' + START + '_' + END, fileFormat: 'CSV',
  selectors: ['district', 'date', 'lat', 'precip_mm', 'tmean_c', 'tmax_c', 'tmin_c', 'pet_mm', 'ndvi', 'soil_moisture',
              'heavy_rain_days', 'dry_days', 'hot_days']});
