
var zone = ee.Geometry.Rectangle([9.3, 34.9, 9.7, 35.2]);

var image = ee.ImageCollection('COPERNICUS/S2_SR')
  .filterDate('2023-06-01', '2023-09-01')
  .filterBounds(zone)
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 10))
  .median();

var ndvi = image.normalizedDifference(['B8', 'B4']).rename('NDVI');

Map.centerObject(zone, 11);
Map.addLayer(ndvi, {min: 0, max: 1, palette: ['brown', 'yellow', 'green']}, 'NDVI');

Export.image.toDrive({
  image: ndvi,
  description: 'NDVI_SidiBouzid_2023',
  scale: 10,
  region: zone,
  fileFormat: 'GeoTIFF'
});
