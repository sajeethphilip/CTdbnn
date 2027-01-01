SELECT TOP 5000 p.objID AS objid, p.ra, p.dec, s.z, p.petroR50_r, p.petroR90_r,
  p.petroMag_g-p.extinction_g AS gmag, p.petroMag_r-p.extinction_r AS rmag
FROM SpecObj AS s JOIN PhotoObjAll AS p ON s.bestObjID = p.objID
WHERE s.class = 'GALAXY' AND s.zWarning = 0 AND s.z BETWEEN 0.01 AND 0.1
  AND (p.g - p.extinction_g) < 16.0 AND p.petroR90_r > 3