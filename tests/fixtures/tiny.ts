# Tiny hand-written .ts fixture (2 channels, unequal length, one NaN, labels sort differently
# as strings and as numbers). Used by tests/data/test_ts_loaders.py to pin what aeon returns.
@problemName Tiny
@timestamps false
@missing true
@univariate false
@dimensions 2
@equalLength false
@seriesLength 4
@classLabel true 1 10 2
@data
1,2,3,4:4,3,2,1:1
5,NaN,7:1,1,1:10
2,4,6,8:9,7,5,3:2
