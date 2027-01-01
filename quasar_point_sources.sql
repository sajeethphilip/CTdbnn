SELECT * FROM (
SELECT TOP 6000 p.objID AS objid, p.ra, p.dec,
  (p.psfMag_u-p.extinction_u) AS u, (p.psfMag_g-p.extinction_g) AS g, (p.psfMag_r-p.extinction_r) AS r, (p.psfMag_i-p.extinction_i) AS i, (p.psfMag_z-p.extinction_z) AS z,
  p.psfMagErr_i AS ei, p.psfMagErr_g AS eg, s.class AS spec_class, s.z AS redshift
FROM SpecObj AS s JOIN PhotoObj AS p ON s.bestObjID = p.objID
WHERE p.type = 6 AND p.clean = 1 AND s.zWarning = 0 AND s.class = 'QSO'
  AND (p.psfMag_i-p.extinction_i) BETWEEN 14.0 AND 21.3
  AND p.psfMagErr_i < 0.4 AND p.psfMagErr_g < 0.2
  AND (p.psfMag_u-p.extinction_u)-(p.psfMag_g-p.extinction_g) BETWEEN -0.25 AND 1.0
  AND (p.psfMag_g-p.extinction_g)-(p.psfMag_r-p.extinction_r) BETWEEN -0.25 AND 0.75
  AND (p.psfMag_r-p.extinction_r)-(p.psfMag_i-p.extinction_i) BETWEEN -0.3 AND 0.5
  AND (p.psfMag_i-p.extinction_i)-(p.psfMag_z-p.extinction_z) BETWEEN -0.3 AND 0.5
  AND (p.objID % 3) = 0
) AS qso
UNION ALL
SELECT * FROM (
SELECT TOP 6000 p.objID AS objid, p.ra, p.dec,
  (p.psfMag_u-p.extinction_u) AS u, (p.psfMag_g-p.extinction_g) AS g, (p.psfMag_r-p.extinction_r) AS r, (p.psfMag_i-p.extinction_i) AS i, (p.psfMag_z-p.extinction_z) AS z,
  p.psfMagErr_i AS ei, p.psfMagErr_g AS eg, s.class AS spec_class, s.z AS redshift
FROM SpecObj AS s JOIN PhotoObj AS p ON s.bestObjID = p.objID
WHERE p.type = 6 AND p.clean = 1 AND s.zWarning = 0 AND s.class = 'STAR'
  AND (p.psfMag_i-p.extinction_i) BETWEEN 14.0 AND 21.3
  AND p.psfMagErr_i < 0.4 AND p.psfMagErr_g < 0.2
  AND (p.psfMag_u-p.extinction_u)-(p.psfMag_g-p.extinction_g) BETWEEN -0.25 AND 1.0
  AND (p.psfMag_g-p.extinction_g)-(p.psfMag_r-p.extinction_r) BETWEEN -0.25 AND 0.75
  AND (p.psfMag_r-p.extinction_r)-(p.psfMag_i-p.extinction_i) BETWEEN -0.3 AND 0.5
  AND (p.psfMag_i-p.extinction_i)-(p.psfMag_z-p.extinction_z) BETWEEN -0.3 AND 0.5
  AND (p.objID % 3) = 0
) AS star
UNION ALL
SELECT * FROM (
SELECT TOP 6000 p.objID AS objid, p.ra, p.dec,
  (p.psfMag_u-p.extinction_u) AS u, (p.psfMag_g-p.extinction_g) AS g, (p.psfMag_r-p.extinction_r) AS r, (p.psfMag_i-p.extinction_i) AS i, (p.psfMag_z-p.extinction_z) AS z,
  p.psfMagErr_i AS ei, p.psfMagErr_g AS eg, s.class AS spec_class, s.z AS redshift
FROM SpecObj AS s JOIN PhotoObj AS p ON s.bestObjID = p.objID
WHERE p.type = 6 AND p.clean = 1 AND s.zWarning = 0 AND s.class = 'GALAXY'
  AND (p.psfMag_i-p.extinction_i) BETWEEN 14.0 AND 21.3
  AND p.psfMagErr_i < 0.4 AND p.psfMagErr_g < 0.2
  AND (p.psfMag_u-p.extinction_u)-(p.psfMag_g-p.extinction_g) BETWEEN -0.25 AND 1.0
  AND (p.psfMag_g-p.extinction_g)-(p.psfMag_r-p.extinction_r) BETWEEN -0.25 AND 0.75
  AND (p.psfMag_r-p.extinction_r)-(p.psfMag_i-p.extinction_i) BETWEEN -0.3 AND 0.5
  AND (p.psfMag_i-p.extinction_i)-(p.psfMag_z-p.extinction_z) BETWEEN -0.3 AND 0.5
) AS galaxy