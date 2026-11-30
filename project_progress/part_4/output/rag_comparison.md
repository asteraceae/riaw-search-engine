# Baseline RAG vs improved RAG

Model: openai/gpt-oss-20b

## men running shoes

normal query (Part 2 test query Q5) — 76 results

**Baseline:**

```
- Best Product: SHOFN3EJHXHGSGUC RS-7250 Running Shoes For Men (Black)  
- Why: This product is a dedicated running shoe model (RS‑7250) rather than a generic multicolor option, suggesting it’s designed for performance. The Black color is classic and versatile, making it suitable for a wide range of running styles and shoe‑lacing preferences.  
- Alternative: SHOFN3EJZVGC6GH8 RS-7250 Running Shoes For Women (Navy)  (if looking for a slightly different color or fit).
```

**Improved:**

```
Summary: The results list 10 men’s running shoes in various colors and prices.  
Best product: SHOESS9ZEZ6TEQUJ – Running Shoes For Men (Multicolor) (1440 INR, 4.3/5)  
Why: It’s for men, in stock, and has the highest rating among the options.  
Alternative: SHOFTZFQQYKC8HY6 – Running Shoes For Men (Yellow) – 4.1/5, good value.
```

## women cotton kurta under 500

price constraint: the baseline does not see the prices — 121 results

**Baseline:**

```
There are no good products that fit the request based on the retrieved results.
```

**Improved:**

```
Summary: The results contain 10 products, mostly cotton blend, but a few pure cotton options under 500 INR.  
Best product: KTAFZTBNTJSU5KVN - Women Solid Pure Cotton Straight Kurta (Orange) (390 INR, 4.1/5)  
Why: It is a women’s pure cotton kurta priced at 390 INR, below the 500 INR limit, and has a solid 4.1/5 rating.  
Alternative: KTAFZFFPZVKCYV5T - Women Striped Pure Cotton Straight Kurta (Pink) - 495 INR, 4.1/5.
```

## women black round neck tshirt

the baseline does not see the rating, the price and the stock — 1189 results

**Baseline:**

```
- Best Product: TSHFWGWGANGFDEGK Solid Women Round Neck Black T-Shirt  
- Why: This shirt is a clean, single‑color black t‑shirt with a classic round neck, making it versatile for layering or casual wear. It offers a simple, wardrobe‑essential style that matches the user’s request for a basic black round neck top.  
- Alternative: TSHFZYSPWDXQMGEP Printed Women Round Neck Black T-Shirt (adds a subtle print if a bit more flair is desired).
```

**Improved:**

```
Summary: The results contain black round‑neck t‑shirts for women in various fabrics and designs.  
Best product: TSHFZYSPWDXQMGEP – Printed Women Round Neck Black T-Shirt (399 INR, 5.0/5)  
Why: It is a women’s black round‑neck t‑shirt, in stock, with the highest rating and the lowest price among top‑rated options.  
Alternative: TSHFW34TRTUXVKHD – Printed Women Round Neck Black T-Shirt – also 5.0/5, pure cotton, slightly higher price.
```

## women sports bra

no product contains all the words (relaxed search) — 1201 results (relaxed search)

**Baseline:**

```
There are no good products that fit the request based on the retrieved results.
```

**Improved:**

```
There are no good products that fit the request based on the retrieved results. The results contain sports shoes, sports jackets, and sports shorts for women in various colors and fabrics.
```

## laptop

no result at all — 0 results

**Baseline:**

```
There are no good products that fit the request based on the retrieved results.
```

**Improved:**

```
There are no good products that fit the request based on the retrieved results. The search engine did not find any product for this request.
```

